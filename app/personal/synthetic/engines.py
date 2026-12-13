# SPDX-License-Identifier: GPL-3.0-or-later
"""Engine interface and CPU empirical marginal models."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import norm, rankdata

from operations import checkpoint
from .io import scalar
from .metadata import CATEGORICAL, Variable, prepared
from .missingness import conditional_choices, fit_patterns


@dataclass(frozen=True)
class EngineInfo:
    name: str
    dependencies: tuple[str, ...]
    devices: tuple[str, ...]
    limitations: str
    deterministic: str


class Engine(Protocol):
    info: EngineInfo

    def fit(self, frame: pd.DataFrame, variables: list[Variable], seed: int, options: dict): ...
    def sample(self, model, rows: int, rng: np.random.Generator, *, condition=None) -> pd.DataFrame: ...


def correlation_factor(matrix):
    """Project a symmetric estimate onto correlation matrices, then factor it."""
    eig, vectors = np.linalg.eigh(matrix)
    root = vectors * np.sqrt(np.maximum(eig, 0))
    return root / np.linalg.norm(root, axis=1, keepdims=True)


def _marginal(series, variable):
    valid = series.dropna()
    kind = variable.kind
    if kind == 'datetime':
        valid = valid.astype('int64')
    if kind in CATEGORICAL:
        categories = variable.categories
        if categories is None:
            categories = [scalar(value) for value in pd.unique(valid)]
            if not all(type(value) in (str, int, float, bool) for value in categories):
                raise ValueError(f'{variable.name}: convert mixed or unsupported categories explicitly')
            categories.sort(key=lambda value: (type(value).__name__, value))
        if len(categories) > 500:
            raise ValueError(f'{variable.name}: more than 500 categories; exclude, group or declare an ID')
        codes = pd.Categorical(valid, categories=categories).codes
        if (codes < 0).any():
            raise ValueError(f'{variable.name}: unrecognized categorical values')
        counts = np.bincount(codes, minlength=len(categories))
        values, frequencies = np.asarray(categories, dtype=object)[counts > 0], counts[counts > 0]
        observed = codes
    else:
        observed = valid.to_numpy()
        values, frequencies = np.unique(observed, return_counts=True)
    ranks = np.full(len(series), np.nan)
    attenuation = 1.
    if len(valid):
        if 1 < len(values) <= 50 and kind != 'continuous':
            weights = frequencies / frequencies.sum()
            cuts = ndtri(np.r_[0., np.cumsum(weights)[:-1], 1.])
            densities = norm.pdf(cuts)
            means = (densities[:-1] - densities[1:]) / weights
            _, locations = np.unique(observed, return_inverse=True)
            ranks[series.notna().to_numpy()] = means[locations]
            attenuation = np.sqrt(np.dot(weights, means**2))
        else:
            ranks[series.notna().to_numpy()] = ndtri((rankdata(observed) - .5) / len(valid))
    return {'values': [scalar(value) for value in values], 'counts': frequencies.tolist(),
            'kind': kind, 'dtype': variable.dtype, 'categories': variable.categories,
            'missing': float(series.isna().mean()), 'precision': variable.precision,
            'distribution': variable.distribution if variable.method == 'parametric' else None,
            'probabilities': variable.probabilities, 'bounds': variable.bounds}, ranks, attenuation


def _restore(values, spec):
    dtype = pd.api.types.pandas_dtype(spec['dtype'])
    if spec['kind'] == 'datetime':
        if isinstance(dtype, pd.DatetimeTZDtype):
            return pd.Series(pd.to_datetime(values, unit=dtype.unit, utc=True).tz_convert(dtype.tz)).astype(dtype)
        unit = np.datetime_data(dtype)[0]
        return pd.Series(np.asarray(values, dtype='int64').astype(f'datetime64[{unit}]')).astype(dtype)
    if spec['kind'] == 'ordinal' or isinstance(dtype, pd.CategoricalDtype):
        categories = spec['categories'] or spec['values']
        return pd.Series(pd.Categorical(values, categories=categories, ordered=spec['kind'] == 'ordinal'))
    return pd.Series(values, dtype=dtype)


def _decode(uniform, spec):
    if not spec['values']:
        if spec['kind'] == 'datetime':
            return pd.Series(pd.NaT, index=range(len(uniform)), dtype=spec['dtype'])
        return pd.Series(pd.array([None] * len(uniform),
                                   dtype={'int64': 'Int64', 'bool': 'boolean'}.get(spec['dtype'], spec['dtype'])))
    domain = spec['values']
    counts = np.asarray(spec['counts'], dtype=float)
    cumulative = np.cumsum(counts) / counts.sum()
    if spec['distribution'] is not None:
        from .simulation import distribution
        values = distribution(spec['distribution']).ppf(np.clip(uniform, 1e-12, 1 - 1e-12))
        if spec['kind'] == 'discrete':
            values = np.rint(values)
    elif spec['probabilities'] is not None:
        from .simulation import probabilities
        domain = spec['categories'] or domain
        cumulative = np.cumsum(probabilities(spec['probabilities'], len(domain)))
        values = np.asarray(domain, dtype=object)[np.searchsorted(cumulative, uniform, side='right').clip(max=len(domain)-1)]
    elif spec['kind'] == 'continuous' and not pd.api.types.is_integer_dtype(spec['dtype']):
        values = np.interp(uniform, cumulative - .5 * counts / counts.sum(), domain)
    else:
        index = np.searchsorted(cumulative, uniform, side='right').clip(max=len(domain)-1)
        values = np.asarray(domain, dtype=object)[index]
    if spec['precision'] is not None and spec['kind'] in ('continuous', 'discrete'):
        values = np.round(np.asarray(values, dtype=float), spec['precision'])
    if spec['bounds'] is not None and spec['kind'] in ('continuous', 'discrete'):
        values = np.clip(values, *spec['bounds'])
    return _restore(values, spec)


def _put_missing(series, mask):
    if mask.any():
        dtype = series.dtype
        if isinstance(dtype, np.dtype) and dtype.kind in 'iub':
            equivalent = 'boolean' if dtype.kind == 'b' else f'{"U" if dtype.kind == "u" else ""}Int{dtype.itemsize * 8}'
            series = series.astype(equivalent)
        series = series.mask(mask)
    return series


class EmpiricalEngine:
    def __init__(self, correlated: bool):
        self.correlated = correlated
        self.info = EngineInfo(
            'gaussian-copula' if correlated else 'independent', ('numpy', 'pandas', 'scipy'), ('cpu',),
            'Latent Gaussian correlations approximate ordered and encoded mixed associations.'
            if correlated else 'Independent empirical marginals. Baseline for fidelity.',
            'Seeded on the same dependency versions and numerical runtime.')

    def fit(self, frame, variables, seed, options):
        if options.keys() - {'missing_policy', 'missing_by', 'missing_group_min_rows'}:
            raise ValueError('Unknown empirical engine parameter')
        policy = options.get('missing_policy', 'conditional' if self.correlated else 'marginal')
        if policy not in ('conditional', 'joint', 'marginal', 'complete'):
            raise ValueError('missing_policy must be conditional, joint, marginal or complete')
        marginals, scores, active, attenuation = {}, [], [], []
        group_candidates, prepared_columns = [], {}
        for variable in variables:
            checkpoint('synthetic-fit')
            series = prepared(frame, variable)
            spec, latent, scaling = _marginal(series, variable)
            if policy in ('conditional', 'joint'):
                prepared_columns[variable.name] = series
            if variable.kind in (*CATEGORICAL, 'discrete') and variable.method == 'empirical':
                group_candidates.append(variable.name)
            if policy == 'complete' and not spec['values']:
                raise ValueError(f'{variable.name}: no observed values for complete output')
            marginals[variable.name] = spec
            if len(spec['values']) > 1:
                active.append(variable.name)
                scores.append(latent)
                attenuation.append(scaling)
        factor = None
        if self.correlated and active:
            latent = pd.DataFrame(np.column_stack(scores))
            corr = latent.corr(min_periods=3).fillna(0).to_numpy()
            # Grouped observations carry less latent variance than continuous ranks.
            # Correct attenuation approximately, then project to a valid correlation.
            corr = (corr / np.outer(attenuation, attenuation)).clip(-.999, .999)
            np.fill_diagonal(corr, 1)
            factor = correlation_factor(corr).tolist()
        data = pd.DataFrame(prepared_columns, index=frame.index, copy=False)
        patterns, conditioning = fit_patterns(data, policy, group_candidates, options)
        return {'marginals': marginals, 'active': active if factor is not None else [],
                'factor': factor, 'missing_policy': policy, 'patterns': patterns,
                'missing_conditioning': conditioning}

    def sample(self, model, rows, rng, *, condition=None):
        active = model['active']
        latent = rng.standard_normal((rows, len(active)))
        if active:
            latent = ndtr(latent @ np.asarray(model['factor']).T)
        locations = {name: i for i, name in enumerate(active)}
        policy = model['missing_policy']
        patterns = model['patterns']
        if patterns is not None:
            weights = np.asarray(patterns['counts'])
            choices = rng.choice(len(weights), rows, p=weights / weights.sum())
        result = {}
        for name, spec in model['marginals'].items():
            checkpoint('synthetic-sample')
            u = latent[:, locations[name]] if name in locations else rng.random(rows)
            series = _decode(u, spec)
            result[name] = _put_missing(series, rng.random(rows) < spec['missing']) if policy == 'marginal' else series
        if patterns is not None:
            conditional_choices(model.get('missing_conditioning'), result, choices, rng)
            combined = np.asarray(patterns['masks'])[choices]
            for index, (name, series) in enumerate(result.items()):
                result[name] = _put_missing(series, combined[:, index])
        return pd.DataFrame(result, index=range(rows))


def registry() -> dict[str, Engine]:
    from .neural import NeuralEngine

    engines = [EmpiricalEngine(True), EmpiricalEngine(False), NeuralEngine('ctgan'), NeuralEngine('tvae')]
    return {engine.info.name: engine for engine in engines}
