# SPDX-License-Identifier: GPL-3.0-or-later
"""Parametric generation, controlled missingness and labeled error injection."""
import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtr

from operations import checkpoint
from .engines import correlation_factor
from .io import check_frame, scalar
from .rules import apply_derived, condition_columns, ordered, predicate

DISTRIBUTIONS = {
    'normal': (stats.norm, {'loc': 0, 'scale': 1}),
    'uniform': (stats.uniform, {'loc': 0, 'scale': 1}),
    'binomial': (stats.binom, {'n': 1, 'p': .5}),
    'poisson': (stats.poisson, {'mu': 1}),
    'lognormal': (stats.lognorm, {'s': 1, 'loc': 0, 'scale': 1}),
    'exponential': (stats.expon, {'loc': 0, 'scale': 1}),
    'beta': (stats.beta, {'a': 1, 'b': 1, 'loc': 0, 'scale': 1}),
    'gamma': (stats.gamma, {'a': 1, 'loc': 0, 'scale': 1}),
    'negative-binomial': (stats.nbinom, {'n': 1, 'p': .5}),
    'student-t': (stats.t, {'df': 5, 'loc': 0, 'scale': 1}),
}


def distribution(spec: dict):
    kind = spec.get('name', 'normal')
    if kind not in DISTRIBUTIONS:
        raise ValueError(f'Unknown distribution {kind}')
    factory, defaults = DISTRIBUTIONS[kind]
    parameters = spec.get('parameters', {})
    if not isinstance(parameters, dict) or parameters.keys() - defaults.keys():
        raise ValueError(f'{kind}: unknown distribution parameter')
    values = defaults | parameters
    if not all(type(value) in (int, float) and math.isfinite(value) for value in values.values()):
        raise ValueError(f'{kind}: parameters must be finite numbers')
    if any(values.get(key, 1) <= 0 for key in ('scale', 'a', 'b', 's', 'df')):
        raise ValueError(f'{kind}: shape and scale must be positive')
    if (values.get('mu', 0) < 0 or not 0 <= values.get('p', .5) <= 1 or
            values.get('n', 1) < 0 or kind == 'binomial' and values['n'] % 1 or
            kind == 'negative-binomial' and min(values['p'], values['n']) <= 0):
        raise ValueError(f'{kind}: invalid count or probability')
    model = factory(**values)
    if not np.isfinite(model.ppf([.001, .5, .999])).all():
        raise ValueError(f'{kind}: parameters do not define finite quantiles')
    return model


def probabilities(values, count):
    vector = np.asarray(values if values is not None else np.full(count, 1 / count), dtype=float)
    if vector.shape != (count,) or not np.isfinite(vector).all() or (vector < 0).any() or not np.isclose(vector.sum(), 1):
        raise ValueError('Category probabilities must be nonnegative and sum to 1')
    return vector / vector.sum()


def rate(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('Rates must be numbers from 0 to 1')
    return value


def impose_missing(frame, specs, rng):
    """Evaluate missingness against complete generated covariates."""
    masks = {}
    for name, config in specs.items():
        checkpoint('synthetic-sample')
        if type(config) in (int, float):
            config = {'rate': config}
        mechanism = config.get('mechanism', 'mcar')
        probability = rate(config.get('rate', 0))
        if mechanism == 'mcar':
            if 'when' in config:
                raise ValueError(f'{name}: MCAR cannot have a condition')
        elif mechanism in ('mar', 'mnar'):
            depends = condition_columns(config['when'])
            if (name in depends) != (mechanism == 'mnar') or not depends:
                raise ValueError(f'{name}: MAR requires other columns and MNAR requires the target value')
            probability = np.where(predicate(frame, config['when']), probability, rate(config.get('otherwise', 0)))
        else:
            raise ValueError(f'Unknown missingness mechanism: {mechanism}')
        masks[name] = rng.random(len(frame)) < probability
    from .engines import _put_missing
    for name, mask in masks.items():
        frame[name] = _put_missing(frame[name], mask)


def _values(spec, u):
    if 'categories' in spec:
        values = spec['categories']
        if not values or any(type(value) not in (str, bool, float, int) for value in values) or len(set(values)) != len(values):
            raise ValueError('Categories must be distinct scalar values')
        weights = probabilities(spec.get('probabilities'), len(values))
        indices = np.searchsorted(np.cumsum(weights), u, side='right').clip(max=len(values)-1)
        return np.asarray(values, dtype=object)[indices]
    if 'constant' in spec:
        return np.repeat(spec['constant'], len(u))
    if 'date_range' in spec:
        start, end = (pd.Timestamp(value) for value in spec['date_range'])
        days = (end - start).days
        if start.tz is not None or end.tz is not None or days < 0 or days >= 100000:
            raise ValueError('Use an ordered, timezone-free date_range shorter than 100000 days')
        offsets = np.minimum(np.floor(u * (days + 1)), days).astype(int)
        return (start + pd.to_timedelta(offsets, unit='D')).to_numpy()
    model = distribution(spec.get('distribution', {}))
    if 'bounds' in spec:
        lower, upper = spec['bounds']
        if not np.isfinite([lower, upper]).all() or not lower <= upper:
            raise ValueError('bounds must be finite and ordered')
        lq = model.cdf(math.ceil(lower) - 1) if hasattr(model, 'pmf') else model.cdf(lower)
        hq = model.cdf(upper)
        if not hq > lq:
            raise ValueError('Distribution has no probability inside configured bounds')
        u = lq + (hq - lq) * u
    raw = model.ppf(np.clip(u, np.nextafter(0., 1.), np.nextafter(1., 0.)))
    if not np.isfinite(raw).all():
        raise ValueError('Sample outside representable range')
    if 'bounds' in spec:
        raw = raw.clip(*spec['bounds'])
    return raw


class SchemaSampler:
    def __init__(self, config: dict):
        columns = config.get('columns', {})
        if not isinstance(columns, dict) or not columns:
            raise ValueError('Provide a nonempty columns object')
        self.formulas = {name: spec['derived'] for name, spec in columns.items() if 'derived' in spec}
        self.specs = {name: spec for name, spec in columns.items() if name not in self.formulas}
        self.order = ordered(
            {name: set().union(*(condition_columns(conditional['when']) for conditional in spec.get('conditional', [])))
             for name, spec in self.specs.items()}, [])
        self.missing = {name: spec['missing'] for name, spec in self.specs.items() if 'missing' in spec}
        if set(self.order) & set(self.formulas):
            raise ValueError('Derived columns are computed after base columns')
        names = [name for name in self.order if self.specs[name].get('kind') != 'identifier']
        self.locations = {name: i for i, name in enumerate(names)}
        correlations = config.get('correlations', [])
        self.factor = None
        if correlations:
            matrix = np.eye(len(names))
            seen = set()
            for left, right, value in correlations:
                pair = frozenset([left, right])
                if (left not in self.locations or right not in self.locations or left == right or
                        pair in seen or type(value) not in (int, float) or not -1 <= value <= 1):
                    raise ValueError('Invalid or repeated correlation pair')
                seen.add(pair)
                i, j = self.locations[left], self.locations[right]
                matrix[i, j] = matrix[j, i] = value
            if np.linalg.eigvalsh(matrix).min() < -1e-10:
                raise ValueError('Correlation matrix is not positive semidefinite')
            self.factor = correlation_factor(matrix)
        # Validate all branches, even ones that do not occur in a particular run.
        for spec in self.specs.values():
            if spec.get('kind') == 'identifier':
                continue
            _values(spec, np.array([.5]))
            for conditional in spec.get('conditional', []):
                _values(conditional['draw'], np.array([.5]))

    def sample(self, rows, rng, offset):
        frame = pd.DataFrame(index=range(rows))
        correlated = None
        if self.factor is not None:
            correlated = ndtr(rng.standard_normal((rows, len(self.locations))) @ self.factor.T)
        for name in self.order:
            checkpoint('synthetic-sample')
            spec = self.specs[name]
            if spec.get('kind') == 'identifier':
                frame[name] = pd.Series([f'SYN-{i:09d}' for i in range(offset + 1, offset + rows + 1)], dtype='string')
                continue
            u = correlated[:, self.locations[name]] if correlated is not None else rng.random(rows)
            values = _values(spec, u)
            for conditional in reversed(spec.get('conditional', [])):
                mask = predicate(frame, conditional['when']).to_numpy()
                if mask.any():
                    values = values.astype(object)
                    values[mask] = _values(conditional['draw'], u[mask])
            dtype = spec.get('dtype')
            if dtype and pd.api.types.is_integer_dtype(dtype):
                values = np.rint(np.asarray(values, dtype=float))
            series = pd.Series(values).astype(dtype) if dtype else pd.Series(values).infer_objects()
            if 'precision' in spec:
                series = series.round(spec['precision'])
            frame[name] = series
        apply_derived(frame, self.formulas)
        impose_missing(frame, self.missing, rng)
        return apply_derived(frame, self.formulas)


ERROR_TYPES = ('duplicate', 'range', 'missing', 'invalid_category', 'format', 'impossible_date',
               'inconsistent', 'duplicate_id', 'outlier', 'typo', 'encoding', 'incomplete', 'longitudinal')


def inject_errors(frame: pd.DataFrame, errors: list[dict], seed=42) -> tuple[pd.DataFrame, list[dict]]:
    """Corrupt a copy. Report zero-based final row positions and before/after values."""
    check_frame(frame)
    result = frame.reset_index(drop=True).astype(object)
    rng = np.random.default_rng(seed)
    ledger = []
    for spec in errors:
        checkpoint('synthetic-errors')
        kind = spec['type']
        if kind not in ERROR_TYPES:
            raise ValueError(f'Unknown error type: {kind}')
        columns = spec.get('columns', list(frame) if kind in ('duplicate', 'incomplete') else [])
        if (not columns or len(set(columns)) != len(columns) or set(columns) - set(frame) or
                kind in ('duplicate_id', 'longitudinal') and len(columns) != 1):
            raise ValueError(f'{kind}: select valid affected columns')
        candidates = np.arange(len(result))
        if 'when' in spec:
            candidates = candidates[predicate(result, spec['when']).to_numpy()]
        if kind == 'inconsistent' and ('value' not in spec or 'when' not in spec):
            raise ValueError('Inconsistent errors need an explicit value and a triggering condition')
        if kind == 'duplicate_id':
            candidates = candidates[result.loc[candidates, columns[0]].notna().to_numpy()]
            if len(candidates) < 2:
                raise ValueError('duplicate_id requires at least two eligible rows')
            donor, *candidates = rng.permutation(candidates)
        count = round(rate(spec.get('rate', .1)) * len(candidates))
        positions = rng.choice(candidates, count, replace=False)
        if kind == 'duplicate' and count:
            copies = result.loc[positions].copy().reset_index(drop=True)
            start = len(result)
            result = pd.concat([result, copies], ignore_index=True)
            ledger.extend({'row': start + index, 'type': kind, 'source_row': int(row),
                           'column': None, 'original': None, 'injected': None}
                          for index, row in enumerate(positions))
            continue
        for name in columns:
            checkpoint()
            numeric = pd.to_numeric(frame[name], errors='coerce').dropna()
            for row in positions:
                old = result.at[row, name]
                if 'value' in spec:
                    new = spec['value']
                elif kind in ('missing', 'incomplete'):
                    new = None
                elif kind == 'duplicate_id':
                    new = result.at[donor, name]
                elif kind in ('range', 'outlier'):
                    if numeric.empty:
                        raise ValueError(f'{name}: numeric errors require numeric values or a configured value')
                    step = max(1., float(numeric.max() - numeric.min()))
                    new = float(numeric.max()) + step * (10 if kind == 'outlier' else 1)
                elif kind == 'longitudinal':
                    if not pd.api.types.is_datetime64_any_dtype(frame[name]):
                        raise ValueError('longitudinal requires a date column or explicit value')
                    new = frame[name].min() - pd.Timedelta(days=365)
                elif kind == 'typo':
                    value = '' if pd.isna(old) else str(old)
                    new = value[1::-1] + value[2:] if len(value) > 1 and value[0] != value[1] else value + 'x'
                elif kind == 'encoding':
                    new = (str(old) + 'é').encode('utf-8').decode('latin-1')
                elif kind == 'inconsistent':
                    raise ValueError('inconsistent requires an explicit value and a condition identifying impacted rows')
                else:
                    new = {'format': '###invalid###', 'invalid_category': '__INVALID__',
                           'impossible_date': '2025-02-30'}[kind]
                    if kind == 'invalid_category':
                        while new in set(frame[name].dropna()):
                            new += '_'
                if pd.isna(old) and pd.isna(new) or pd.notna(old) and pd.notna(new) and old == new:
                    continue
                result.at[row, name] = new
                ledger.append({'row': int(row), 'column': name, 'type': kind,
                               'original': scalar(old), 'injected': scalar(new)})
    return result, ledger
