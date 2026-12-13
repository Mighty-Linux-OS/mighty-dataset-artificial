# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitting, bounded generation and scientific workflows."""
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
import math
import platform
import sys
import time

import numpy as np
import pandas as pd

from operations import checkpoint
from .engines import registry
from .io import check_frame, read_config, write_config
from .metadata import CATEGORICAL, describe, prepared, resolve
from .missingness import validate_conditioning
from .quality import compare, compare_missingness_groups, disclosure_holdout, predictive_utility, privacy
from .rules import apply_constraints, apply_derived, predicate, violations
from .simulation import SchemaSampler, impose_missing, inject_errors, probabilities, rate

VERSION = '0.1.1'
MAX_ROWS = 1_000_000


@dataclass
class Fitted:
    engine: str
    state: object
    config: dict
    columns: list[str]
    identifiers: dict
    versions: dict
    seed: int
    scientific_metadata: dict = field(default_factory=dict)
    scientific_format: str | None = None


@dataclass
class Result:
    frame: pd.DataFrame
    report: dict
    model: Fitted | None = None


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('Seed must be an integer from 0 to 2^64−1')
    return seed


def _rows(rows):
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError(f'Rows must be an integer from 1 to {MAX_ROWS}')
    return rows


def _versions(packages=()):
    result = {'mighty-synthetic': VERSION, 'python': platform.python_version()}
    for name in dict.fromkeys(('numpy', 'pandas', 'scipy', 'pyarrow', 'openpyxl', 'pyreadstat',
                               'scikit-learn', 'matplotlib', *packages)):
        try:
            available_version = version(name)
        except PackageNotFoundError:
            available_version = None
        available_version = available_version or getattr(sys.modules.get(name), '__version__', None)
        if available_version:
            result[name] = available_version
    return result


def _engine(name):
    engines = registry()
    if name not in engines:
        raise ValueError(f'Unknown engine {name}. Choose from: {", ".join(engines)}')
    return engines[name]


def engines() -> list[dict]:
    from importlib.util import find_spec

    return [asdict(engine.info) | {'available': all(find_spec(name) is not None for name in engine.info.dependencies)}
            for engine in registry().values()]


def _identified(series, variable):
    if pd.api.types.is_integer_dtype(series):
        source = series.dropna()
        lo, hi = -(2**63), 2**63 - 1
        value = int(source.max()) if len(source) else 0
        if value <= hi - MAX_ROWS * 100:
            return {'kind': 'integer', 'start': value + 1, 'step': 1}
        value = int(source.min())
        if value >= lo + MAX_ROWS * 100:
            return {'kind': 'integer', 'start': value - 1, 'step': -1}
    stem = 'SYN-'
    values = series.dropna().astype(str)
    while values.str.startswith(stem).any():
        stem += 'X-'
    return {'kind': 'text', 'prefix': stem}


def _metadata_attrs(frame, columns, rename=None):
    rename = rename or {}
    source = frame.attrs.get('scientific_metadata', {})
    return {attribute: {rename.get(k, k): v for k, v in info.items() if k in columns}
            for attribute, info in source.items() if isinstance(info, dict)}


def _selected_reference(frame, config):
    result, kinds, orders, rename = {}, {}, {}, {}
    for item in resolve(frame, config):
        if item.exclude or item.sensitive or item.kind == 'identifier' or item.name not in frame:
            continue
        name = item.output_name or item.name
        result[name] = prepared(frame, item)
        kinds[name] = item.kind
        if item.kind == 'ordinal' and item.categories:
            orders[name] = item.categories
        rename[item.name] = name
    selected = pd.DataFrame(result, index=frame.index)
    selected.attrs['scientific_metadata'] = _metadata_attrs(frame, rename, rename)
    return selected, kinds, orders


def fit(frame: pd.DataFrame, *, engine='gaussian-copula', config=None, seed=42) -> Fitted:
    """Fit in memory. Sensitive, excluded, derived and identifier fields are skipped."""
    checkpoint('synthetic-fit')
    _seed(seed)
    config = config or {}
    all_variables = resolve(frame, config)
    variables = [item for item in all_variables if not item.exclude and not item.sensitive]
    if not variables:
        raise ValueError('All columns were excluded')
    supported = _engine(engine)
    variables_to_fit, identifiers = [], {}
    for variable in variables:
        if variable.derived:
            continue
        if variable.kind == 'identifier':
            identifiers[variable.name] = _identified(frame[variable.name], variable)
            continue
        if variable.method == 'parametric':
            from .simulation import distribution
            if not variable.distribution or variable.kind not in ('continuous', 'discrete'):
                raise ValueError(f'{variable.name}: parametric methods require a numeric distribution')
            distribution(variable.distribution)
        if variable.probabilities is not None:
            if variable.kind not in CATEGORICAL or not variable.categories:
                raise ValueError(f'{variable.name}: probability overrides require declared categories')
            probabilities(variable.probabilities, len(variable.categories))
        variables_to_fit.append(variable)
    if not (variables_to_fit or identifiers):
        raise ValueError('Select a base column or identifier before deriving other columns')
    state = supported.fit(frame, variables_to_fit, seed, config.get('engine_options', {}))
    names = [item.name for item in variables]
    settings = config | {'columns': {
        **{key: value for key, value in config.get('columns', {}).items() if key in names},
        **{item.name: {'exclude': item.exclude, 'sensitive': item.sensitive}
           for item in all_variables if item.exclude or item.sensitive},
    }}
    return Fitted(engine, state, settings, names, identifiers, _versions(supported.info.dependencies),
                  seed, _metadata_attrs(frame, names), frame.attrs.get('scientific_format'))


def _schedule(rows, quotas):
    if not quotas:
        return [rows]
    shares = [rate(quota['proportion']) for quota in quotas]
    if sum(shares) > 1 + 1e-12:
        raise ValueError('Quota proportions must sum to at most 1')
    exact = rows * np.asarray([*shares, max(0., 1 - sum(shares))])
    counts = np.floor(exact).astype(int)
    for index in np.argsort(counts - exact, kind='stable')[:rows - counts.sum()]:
        counts[index] += 1
    return counts.tolist()


def _scenario(frame, changes):
    for change in changes:
        name = change['column']
        mask = predicate(frame, change['when']) if 'when' in change else slice(None)
        if 'value' in change:
            frame.loc[mask, name] = change['value']
        else:
            shift, scale = change.get('shift', 0), change.get('scale', 1)
            if not np.isfinite([shift, scale]).all():
                raise ValueError('Scenario scale and shift must be finite')
            series = frame[name].astype(float)
            frame[name] = series
            frame.loc[mask, name] = series.loc[mask] * scale + shift


def _collect(draw, rows, seed, config, formulas, variables):
    _rows(rows)
    rng = np.random.default_rng(_seed(seed))
    if not variables or rows * len(variables) > 30_000_000:
        raise ValueError('Select at least one column and at most 30 million output cells per run')
    rules = config.get('constraints', [])
    conditions = config.get('conditions', [])
    quotas = config.get('quotas', [])
    targets = _schedule(rows, quotas)
    remaining = targets.copy()
    limit = config.get('max_batches', 50)
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError('max_batches must be an integer from 1 to 1000')
    support = config.get('batch_size', 10000)
    if type(support) is not int or not 1 <= support <= 100000:
        raise ValueError('batch_size must be an integer from 1 to 100000')
    # Count a bounded number of rejection attempts in addition to batches for
    # large outputs. Efficient paths can always generate every requested row.
    support = min(support, max(1, 2_000_000 // len(variables)))
    budget = max(limit, math.ceil(rows / support) + limit)
    pieces = []
    counts = [0] * len(rules)
    generated = rejected = repaired = filtered = 0
    candidate_limit = min(10_000_000, max(rows, 150_000_000 // len(variables)))
    unique = [tuple(rule['columns']) for rule in rules
              if rule.get('type') == 'unique' and rule.get('action', 'reject') != 'warn']
    seen = {key: set() for key in unique}
    for _ in range(budget):
        checkpoint('synthetic-sample')
        pending = sum(remaining)
        if not pending or generated >= candidate_limit:
            break
        requested = max(128, pending) if (conditions or rules or quotas) else pending
        count = min(support, requested, candidate_limit - generated)
        frame = draw(count, rng, generated)
        generated += count
        apply_derived(frame, formulas)
        bad, stats = apply_constraints(frame, rules, formulas)
        rejected += int(bad.sum())
        repaired += stats['repaired']
        counts = [a + b for a, b in zip(counts, stats['observed'])]
        eligible = frame.loc[~bad].copy()
        if conditions:
            valid = predicate(eligible, {'all': conditions})
            filtered += int((~valid).sum())
            eligible = eligible.loc[valid].copy()
        masks = [predicate(eligible, quota['when']).to_numpy() for quota in quotas]
        hits = np.sum(masks, axis=0) if masks else np.zeros(len(eligible), dtype=int)
        if (hits > 1).any():
            raise ValueError('Quota conditions overlap for generated rows; define disjoint groups')
        for index, mask in enumerate([*masks, hits == 0]):
            amount = remaining[index]
            if not amount:
                continue
            part = eligible.loc[mask]
            if unique and len(part):
                keep = np.ones(len(part), dtype=bool)
                for key in unique:
                    tuples = list(part[list(key)].itertuples(index=False, name=None))
                    has_null = part[list(key)].isna().any(axis=1).to_numpy()
                    duplicate = np.asarray([not skip and row in seen[key] for skip, row in zip(has_null, tuples)])
                    keep &= ~duplicate
                    if duplicate.any() and any(rule.get('action') == 'stop' and tuple(rule.get('columns', ())) == key
                                               for rule in rules if rule.get('type') == 'unique'):
                        raise ValueError('Unique stop constraint violated across batches')
                rejected += int((~keep).sum())
                part = part.loc[keep]
            part = part.head(amount)
            if len(part):
                pieces.append(part)
                remaining[index] -= len(part)
                for key in unique:
                    seen[key].update(part[list(key)].dropna().itertuples(index=False, name=None))
    if any(remaining):
        raise ValueError(f'Conditions or constraints could not be met after {generated} candidates; missing rows by quota/remainder: {remaining}')
    frame = pd.concat(pieces, ignore_index=True)[variables]
    failures = violations(frame, rules)
    if any(count and rule.get('action', 'reject') != 'warn' for count, rule in zip(failures, rules)):
        raise ValueError('A dataset-wide constraint failed after candidate batches were combined')
    report = {'candidates': generated, 'discarded_by_constraints': rejected, 'repaired_candidates': repaired,
              'filtered_by_conditions': filtered, 'constraints': [
                  {'name': rule.get('name', rule.get('type', 'predicate')),
                   'action': rule.get('action', 'reject'), 'candidate_violations': count,
                   'output_violations': final} for rule, count, final in zip(rules, counts, failures)],
              'quota_rows': targets[:-1] if quotas else [], 'remainder_rows': targets[-1] if quotas else rows}
    return frame, report


def _run_info(mode, engine, rows, seed, config, versions):
    return {'mode': mode, 'algorithm': engine, 'algorithm_version': VERSION, 'rows': rows,
            'seed': seed, 'configuration': config, 'versions': versions}


def sample(model: Fitted, rows: int, *, seed=None, config=None) -> Result:
    seed = model.seed if seed is None else seed
    settings = model.config | (config or {})
    columns = model.config.get('columns', {})
    settings['columns'] = columns
    engine = _engine(model.engine)
    formulas = {name: item['derived'] for name, item in columns.items() if item.get('derived')}
    missing = {name: item['missing'] for name, item in columns.items() if item.get('missing') is not None and name not in formulas}

    native_condition = next((condition for condition in settings.get('conditions', [])
                             if condition.get('op', 'eq') == 'eq' and 'value' in condition), None)

    def draw(count, rng, offset):
        frame = engine.sample(model.state, count, rng, condition=native_condition)
        for name, spec in model.identifiers.items():
            indices = np.arange(offset, offset + count, dtype='int64')
            if spec['kind'] == 'integer':
                if len(indices) and not -(2**63) <= spec['start'] + spec['step'] * int(indices[-1]) < 2**63:
                    raise ValueError('Generated numeric identifier exceeded int64 range')
                frame[name] = (spec['start'] + spec['step'] * indices).astype('int64')
            else:
                frame[name] = pd.Series([f"{spec['prefix']}{index + 1:09d}" for index in indices], dtype='string')
        _scenario(frame, settings.get('modifications', []))
        impose_missing(frame, missing, rng)
        return frame

    start = time.perf_counter()
    frame, diagnostics = _collect(draw, rows, seed, settings, formulas, model.columns)
    rename = {key: value['output_name'] for key, value in columns.items() if value.get('output_name')}
    frame = frame.rename(columns=rename)
    frame.attrs['scientific_format'] = model.scientific_format
    frame.attrs['scientific_metadata'] = {
        key: {rename.get(name, name): value for name, value in values.items()}
        for key, values in model.scientific_metadata.items()}
    altered = any(settings.get(key) for key in ('modifications', 'quotas')) or any(
        item.get('missing') is not None or item.get('probabilities') is not None or
        item.get('method') == 'parametric' for item in columns.values())
    mode = 'scientific-simulation' if altered else 'statistical-fidelity'
    result = _run_info(mode, model.engine, rows, seed, settings, model.versions)
    result.update(diagnostics, seconds={'generation': time.perf_counter() - start},
                  engine=asdict(engine.info))
    if model.engine in ('gaussian-copula', 'independent'):
        chosen = model.state.get('missing_conditioning') or {}
        policy = model.state['missing_policy']
        fitted = chosen.get('groups', [])
        result['missingness'] = {
            'policy': policy,
            'effective_policy': 'joint' if policy == 'conditional' and not fitted else policy,
            'group_columns': [rename.get(name, name) for name in chosen.get('columns', [])],
            'estimated_groups': len(fitted),
            'minimum_rows': chosen.get('minimum_rows'),
            'selection': chosen.get('selection'),
            'fallback_reference_rows': chosen.get('fallback_reference_rows'),
        }
    return Result(frame, result, model)


def from_schema(config: dict, rows=None, *, seed=42) -> Result:
    rows = config.get('rows', 1000) if rows is None else rows
    sampler = SchemaSampler(config)
    start = time.perf_counter()
    frame, diagnostics = _collect(sampler.sample, rows, seed, config, sampler.formulas, list(config['columns']))
    result = _run_info('generation-from-scratch', 'parametric-schema', rows, seed, config, _versions())
    result.update(diagnostics, seconds={'generation': time.perf_counter() - start})
    return Result(frame, result)


def _split(frame, target, seed, holdout):
    from sklearn.model_selection import train_test_split

    fraction = rate(holdout)
    if not 0 < fraction < 1:
        raise ValueError('The holdout fraction must be between 0 and 1')
    stratify = None
    if target.get('task', 'classification') == 'classification':
        stratify = frame[target['target']].astype('string').fillna('__MIGHTY_MISSING__')
    try:
        return train_test_split(frame, test_size=fraction, random_state=seed % 2**32, stratify=stratify)
    except ValueError as error:
        raise ValueError('The requested real split is not possible for the target distribution and fraction') from error



def _partition(frame, config, seed):
    target = config.get('utility')
    options = config.get('privacy', {})
    if target:
        return _split(frame, target, seed, target.get('holdout', .25))
    if options.get('membership') or options.get('attribute'):
        fraction = rate(options.get('holdout', .25))
        count = math.ceil(fraction * len(frame))
        if not 0 < count < len(frame):
            raise ValueError('The disclosure holdout must leave rows for both partitions')
        permutation = np.random.default_rng(seed).permutation(len(frame))
        return frame.iloc[permutation[count:]], frame.iloc[permutation[:count]]
    return frame, None


def validate(original: pd.DataFrame, synthetic: pd.DataFrame, *, config=None, seed=42,
             reference_kind='provided-reference', missing_by=()) -> dict:
    """Compare against an original table without fitting or estimating predictive utility."""
    config = config or {}
    reference, kinds, orders = _selected_reference(original, config)
    if reference.shape[1] == 0:
        return {'quality': {'evaluated_columns': [], 'reason': 'No eligible comparison columns'},
                'privacy': {'evaluated_columns': [], 'formal_guarantee': None}}
    checkpoint('synthetic-quality')
    report = compare(reference, synthetic, kinds=kinds, orders=orders, subgroups=config.get('subgroups'),
                     thresholds=config.get('thresholds'), reference_kind=reference_kind)
    columns = list(missing_by)
    if not columns:
        chosen = config.get('engine_options', {}).get('missing_by') or []
        mapping = config.get('columns', {})
        columns = [mapping.get(name, {}).get('output_name', name) for name in chosen]
    if columns:
        report['missingness_by_group'] = compare_missingness_groups(reference, synthetic, columns)
    options = {key: value for key, value in config.get('privacy', {}).items()
               if key not in ('membership', 'attribute', 'holdout')}
    risk = privacy(reference, synthetic, kinds=kinds, seed=seed, **options)
    return {'quality': report, 'privacy': risk}


def generate(frame: pd.DataFrame, rows=None, *, engine='gaussian-copula', config=None, seed=42,
             evaluate=True) -> Result:
    """Provide the same local fit, sample and quality workflow to CLI and GTK."""
    _seed(seed)
    config = config or {}
    target = config.get('utility')
    privacy_options = config.get('privacy', {})
    membership = privacy_options.get('membership', False)
    attribute = privacy_options.get('attribute')
    if target and not isinstance(target, dict):
        raise ValueError('utility must contain the target and task settings')
    if target and not any(
            item.name == target.get('target') and not (item.sensitive or item.exclude or item.derived)
            and item.kind != 'identifier' for item in resolve(frame, config)):
        raise ValueError('Use a prediction target available for training and synthesis')
    try:
        training, heldout = _partition(frame, config, seed)
    except ImportError as error:
        raise ValueError('Predictive utility requires optional scikit-learn') from error
    start = time.perf_counter()
    model = fit(training, engine=engine, config=config, seed=seed)
    duration = time.perf_counter() - start
    result = sample(model, len(frame) if rows is None else rows, seed=seed)
    result.report['seconds']['training'] = duration
    if evaluate:
        result.report.update(validate(training, result.frame, config=config, seed=seed,
                                      reference_kind='training-partition' if heldout is not None else 'fitting-data',
                                      missing_by=result.report.get('missingness', {}).get('group_columns', ())))
        if heldout is not None:
            train, kinds, _ = _selected_reference(training, config)
            test, _, _ = _selected_reference(heldout, config)
            if target:
                target_name = config.get('columns', {}).get(target['target'], {}).get('output_name', target['target'])
                result.report['utility'] = predictive_utility(
                    train, test, result.frame, target=target_name, task=target.get('task', 'classification'),
                    seed=seed, subgroups=config.get('subgroups'))
            if membership or attribute:
                result.report['privacy'].update(disclosure_holdout(
                    train, test, result.frame, kinds=kinds, seed=seed, max_rows=privacy_options.get('max_rows', 1500),
                    membership=membership, attribute=attribute))
    return result


def save_model(model: Fitted, path) -> None:
    if model.engine not in ('gaussian-copula', 'independent'):
        raise ValueError('Safe model export is available for the empirical engines')
    write_config(path, {'model_version': 1, 'model': asdict(model)})


def load_model(path) -> Fitted:
    content = read_config(path)
    if content.get('model_version') != 1:
        raise ValueError('Unsupported model format')
    model = Fitted(**content['model'])
    if model.engine not in ('gaussian-copula', 'independent') or not isinstance(model.state, dict):
        raise ValueError('Expected an empirical model')
    state = model.state
    names = list(state['marginals'])
    active = state['active']
    if not isinstance(model.columns, list) or not all(isinstance(name, str) for name in model.columns):
        raise ValueError('Invalid model column names')
    if len(set(model.columns)) != len(model.columns) or not set(names) <= set(model.columns):
        raise ValueError('Invalid empirical model columns')
    if state['missing_policy'] not in ('marginal', 'joint', 'conditional', 'complete') or not set(active) <= set(names):
        raise ValueError('Invalid empirical model settings')
    if active:
        factor = np.asarray(state['factor'], dtype=float)
        if factor.shape != (len(active), len(active)) or not np.isfinite(factor).all():
            raise ValueError('Invalid model correlation factor')
    for spec in state['marginals'].values():
        counts = np.asarray(spec['counts'], dtype=float)
        if counts.shape != (len(spec['values']),) or (counts <= 0).any() or not np.isfinite(counts).all():
            raise ValueError('Invalid empirical model frequencies')
        rate(spec['missing'])
    patterns = state.get('patterns')
    if patterns is not None:
        masks = np.asarray(patterns['masks'])
        counts = np.asarray(patterns['counts'], dtype=float)
        if masks.dtype != bool or masks.shape != (len(counts), len(names)) or not len(counts):
            raise ValueError('Invalid empirical model missingness dimensions')
        if not np.isfinite(counts).all() or (counts <= 0).any():
            raise ValueError('Invalid empirical model missingness frequencies')
    elif names and state['missing_policy'] in ('joint', 'conditional'):
        raise ValueError('Joint missingness requires patterns')
    conditioning = state.get('missing_conditioning')
    if conditioning is not None:
        if state['missing_policy'] != 'conditional' or patterns is None:
            raise ValueError('Conditional missingness requires global patterns')
        validate_conditioning(conditioning, names, len(patterns['counts']))
    return model
