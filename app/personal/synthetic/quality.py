# SPDX-License-Identifier: GPL-3.0-or-later
"""Comparative statistics, empirical disclosure risk and held-out utility."""
from itertools import combinations
import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from operations import checkpoint
from .io import check_frame, scalar
from .metadata import CATEGORICAL, infer

NUMERIC = ('continuous', 'discrete', 'ordinal', 'datetime')


def numeric_summary(values):
    if not len(values):
        return {}
    varying = len(values) > 1 and np.ptp(values) > np.finfo(float).eps * max(1, abs(values).max())
    return {
        'mean': float(np.mean(values)), 'median': float(np.median(values)),
        'std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
        'variance': float(np.var(values, ddof=1)) if len(values) > 1 else None,
        'quantiles': dict(zip(('min', 'p05', 'p25', 'p75', 'p95', 'max'),
                              np.quantile(values, [0, .05, .25, .75, .95, 1]).tolist())),
        'skew': float(stats.skew(values, bias=False)) if len(values) > 2 and varying else None,
        'excess_kurtosis': float(stats.kurtosis(values, bias=False)) if len(values) > 3 and varying else None,
    }


def _numbers(series, kind, order=None):
    if kind == 'datetime':
        values = pd.to_datetime(series)
        unit = values.dtype.unit if isinstance(values.dtype, pd.DatetimeTZDtype) else np.datetime_data(values.dtype)[0]
        unit_seconds = float(np.timedelta64(1, unit) / np.timedelta64(1, 's'))
        return (values.astype('int64').astype(float) * unit_seconds).where(values.notna())
    if kind == 'ordinal':
        if order is None and isinstance(series.dtype, pd.CategoricalDtype):
            order = series.cat.categories
        if order is not None:
            codes = pd.Series(pd.Categorical(series, categories=order).codes, index=series.index)
            return codes.where(codes >= 0).astype(float)
    return pd.to_numeric(series, errors='coerce').astype(float)


def _counts(series, kind, reference=None):
    if kind in ('continuous', 'discrete', 'datetime'):
        data = _numbers(series, kind)
        valid = _numbers(reference, kind).dropna() if reference is not None else data.dropna()
        if not valid.empty and valid.nunique() > 10:
            cut = np.unique(np.quantile(valid, np.arange(1, 10) / 10))
            return pd.Series(np.searchsorted(cut, data), index=series.index).where(data.notna())
        return data
    return series.astype(object)


def _vectors(left, right):
    x, y = left.value_counts(normalize=True, dropna=False), right.value_counts(normalize=True, dropna=False)
    aligned = pd.concat([x.rename('a'), y.rename('b')], axis=1).fillna(0)
    return aligned.a.to_numpy(), aligned.b.to_numpy()


def _tv(left, right):
    if len(left) == 0 or len(right) == 0:
        return None
    p, q = _vectors(left, right)
    return float(np.abs(p - q).sum() / 2)


def _pairs(frame, kinds, orders, columns, references=None):
    numeric, binned = {}, {}
    for name in columns:
        kind = kinds[name]
        if kind in NUMERIC:
            numeric[name] = _numbers(frame[name], kind, orders.get(name))
        binned[name] = _counts(frame[name], kind, references[name] if references is not None else None)
    for left, right in combinations(columns, 2):
        checkpoint()
        data = pd.DataFrame({'a': binned[left], 'b': binned[right]}).dropna()
        if data.empty:
            pairs = np.empty(0, dtype=object)
        else:
            pairs = pd.Series(list(zip(data.a, data.b)))
        item = {'left': left, 'right': right, 'complete': len(data)}
        if len(data) and data.a.nunique() <= 50 and data.b.nunique() <= 50:
            observed = pd.crosstab(data.a, data.b).to_numpy()
            n = observed.sum()
            expected = observed.sum(axis=0) * observed.sum(axis=1)[:, None] / n
            valid = observed > 0
            item['mutual_information_nats'] = float(
                np.sum(observed[valid] / n * np.log(observed[valid] / expected[valid])))
            degrees = min(observed.shape) - 1
            if degrees:
                item['cramers_v'] = float(np.sqrt(((observed - expected)**2 / expected).sum() / (n * degrees)))
        if left in numeric and right in numeric:
            x, y = numeric[left], numeric[right]
            complete = x.notna() & y.notna()
            x, y = x[complete], y[complete]
            if len(x) > 2 and x.nunique() > 1 and y.nunique() > 1:
                for metric, value in [('pearson', x.corr(y)), ('spearman', x.rank().corr(y.rank()))]:
                    if np.isfinite(value):
                        item[metric] = float(value)
        yield item, pd.Series(pairs, dtype=object)


def associations(frame, kinds, orders=None, max_columns=40):
    cols = [name for name in frame if name in kinds][:max_columns]
    return [pair for pair, _ in _pairs(frame, kinds, orders or {}, cols)]


def _rare(reference, sample, cutoff=.05):
    counts = reference.value_counts(normalize=True, dropna=True)
    levels = counts[counts <= cutoff].index
    if not len(levels):
        return {'categories': 0, 'reproduced': 0, 'reference_rate': 0., 'synthetic_rate': 0.}
    return {'categories': len(levels), 'reproduced': int(sample[sample.isin(levels)].nunique()),
            'reference_rate': float(reference.isin(levels).mean()), 'synthetic_rate': float(sample.isin(levels).mean())}


def compare(original: pd.DataFrame, synthetic: pd.DataFrame, *, kinds=None, orders=None, subgroups=None,
            thresholds=None, max_columns=40, reference_kind='fitting-data') -> dict:
    """Use observed differences and distances as individual metrics."""
    check_frame(original)
    check_frame(synthetic)
    checkpoint('synthetic-quality')
    kinds = kinds or {name: infer(original[name]).kind for name in original}
    orders = orders or {}
    columns = [name for name in original if name in synthetic and kinds.get(name) not in (None, 'identifier')]
    univariate = []
    for name in columns:
        checkpoint()
        x, y = original[name], synthetic[name]
        info = {'name': name, 'kind': kinds[name], 'reference_missing': float(x.isna().mean()),
                'synthetic_missing': float(y.isna().mean())}
        info['missing_delta'] = abs(info['reference_missing'] - info['synthetic_missing'])
        if kinds[name] in NUMERIC:
            a = _numbers(x, kinds[name], orders.get(name)).dropna().to_numpy()
            b = _numbers(y, kinds[name], orders.get(name)).dropna().to_numpy()
            info.update(reference=numeric_summary(a), synthetic=numeric_summary(b))
            if len(a) and len(b):
                info['ks_statistic'] = float(stats.ks_2samp(a, b, method='asymp' if min(len(a), len(b)) > 100 else 'exact').statistic)
                info['wasserstein'] = float(stats.wasserstein_distance(a, b))
                scale = np.sqrt((np.var(a) + np.var(b)) / 2)
                if scale:
                    info['standardized_mean_difference'] = float((np.mean(b) - np.mean(a)) / scale)
        if kinds[name] in CATEGORICAL:
            p, q = _vectors(x, y)
            info.update(total_variation=float(np.abs(p - q).sum() / 2),
                        jensen_shannon_distance=float(jensenshannon(p, q, base=2)), rare=_rare(x, y))
        univariate.append(info)
    paired = []
    cols = columns[:max_columns]
    left = _pairs(original, kinds, orders, cols)
    right = _pairs(synthetic, kinds, orders, cols, original)
    for (a, a_values), (b, b_values) in zip(left, right):
        deltas = {name: abs(a[name] - b[name]) for name in
                  ('pearson', 'spearman', 'cramers_v', 'mutual_information_nats') if name in a and name in b}
        paired.append({'left': a['left'], 'right': a['right'], 'reference': a, 'synthetic': b,
                       'absolute_differences': deltas, 'joint_total_variation': _tv(a_values, b_values)})
    masks = lambda frame: pd.Series(list(map(tuple, frame[columns].isna().to_numpy())))
    groups = []
    from .rules import predicate
    for name, condition in (subgroups or {}).items():
        a, b = original[predicate(original, condition)], synthetic[predicate(synthetic, condition)]
        groups.append({'name': name, 'reference_rows': len(a), 'synthetic_rows': len(b),
                       'reference_rate': len(a) / len(original), 'synthetic_rate': len(b) / len(synthetic),
                       'quality': compare(a, b, kinds=kinds, orders=orders, max_columns=0,
                                          reference_kind=reference_kind)['univariate'] if len(a) and len(b) else []})
    report = {'reference_kind': reference_kind, 'reference_rows': len(original), 'synthetic_rows': len(synthetic),
              'reference_only_columns': [name for name in original if name not in synthetic],
              'synthetic_only_columns': [name for name in synthetic if name not in original],
              'univariate': univariate, 'pairs': paired, 'pair_columns_evaluated': cols, 'subgroups': groups,
              'missing_pattern_total_variation': _tv(masks(original), masks(synthetic)) if columns else None}
    checks = []
    allowed = {'ks_statistic', 'total_variation', 'wasserstein', 'missing_delta',
               'joint_total_variation', 'pearson', 'spearman', 'cramers_v', 'mutual_information_nats',
               'missing_pattern_total_variation', 'standardized_mean_difference'}
    for metric, limit in (thresholds or {}).items():
        if metric not in allowed or type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
            raise ValueError(f'Unknown metric or invalid maximum: {metric}')
        measured = [(item['name'], item[metric]) for item in univariate if metric in item]
        for item in paired:
            key = [item['left'], item['right']]
            value = item.get(metric, item['absolute_differences'].get(metric))
            if value is not None:
                measured.append((key, value))
        if metric == 'missing_pattern_total_variation' and report[metric] is not None:
            measured.append(('dataset', report[metric]))
        checks.append({'metric': metric, 'maximum': limit, 'evaluated': len(measured),
                       'ok': all(abs(value) <= limit for _, value in measured) if measured else None,
                       'failures': [{'scope': scope, 'value': value} for scope, value in measured if abs(value) > limit]})
    report['thresholds'] = checks
    return report



def compare_missingness_groups(original, synthetic, groups):
    """Compare observed absence rates on the same group labels."""
    from .missingness import group_indices

    if not groups or not set(groups) <= (set(original) & set(synthetic)):
        raise ValueError('Select missingness group columns available in both datasets')
    columns = [name for name in original if name in synthetic and name not in groups
               and (original[name].isna().any() or synthetic[name].isna().any())]
    if not columns:
        return {'group_columns': groups, 'groups': []}
    reference = group_indices(original, groups)
    sampled = group_indices(synthetic, groups)
    a_mask, b_mask = original[columns].isna().to_numpy(), synthetic[columns].isna().to_numpy()
    records = []
    for key in dict.fromkeys([*reference, *sampled]):
        checkpoint()
        a = reference.get(key, [])
        b = sampled.get(key, [])
        original_rates = a_mask[a].mean(axis=0).tolist() if len(a) else [None] * len(columns)
        sample_rates = b_mask[b].mean(axis=0).tolist() if len(b) else [None] * len(columns)
        records.append({'key': [scalar(value) for value in key], 'reference_rows': len(a), 'synthetic_rows': len(b),
                        'rates': [{'name': name, 'reference': x, 'synthetic': y,
                                   'absolute_difference': abs(x - y) if x is not None and y is not None else None}
                                  for name, x, y in zip(columns, original_rates, sample_rates)]})
    return {'group_columns': groups, 'groups': records}


def _distance_encoding(original, synthetic, columns, kinds):
    combined = pd.concat([original[columns], synthetic[columns]], ignore_index=True)
    values = []
    for name in columns:
        series = combined[name]
        numeric = kinds[name] in NUMERIC
        if numeric:
            order = original[name].cat.categories if isinstance(original[name].dtype, pd.CategoricalDtype) else None
            data = _numbers(series, kinds[name], order).to_numpy()
            ref = data[:len(original)]
            valid = ref[np.isfinite(ref)]
            if len(valid):
                width = float(valid.max() - valid.min())
                if width > 0:
                    data = (data - valid.min()) / width
                else:
                    data = np.where(np.isnan(data), np.nan, np.where(data == valid[0], 0, 1))
        else:
            codes = pd.factorize(series)[0].astype(float)
            codes[codes < 0] = np.nan
            data = codes
        values.append((data[:len(original)], data[len(original):], numeric))
    return values



def _closest(encoded, rows, reference_rows, neighbors=1):
    distances = np.empty((rows, neighbors))
    indices = np.empty((rows, neighbors), dtype=int)
    for start in range(0, rows, 64):
        checkpoint()
        stop = min(start + 64, rows)
        distance = np.zeros((stop - start, reference_rows))
        for x, y, numeric in encoded:
            a, b = y[start:stop, None], x[None, :]
            missing_a, missing_b = np.isnan(a), np.isnan(b)
            contribution = np.minimum(abs(a - b), 1) if numeric else a != b
            distance += np.where(missing_a | missing_b, missing_a != missing_b, contribution)
        distance /= len(encoded)
        nearest = np.argpartition(distance, neighbors - 1, axis=1)[:, :neighbors]
        values = np.take_along_axis(distance, nearest, axis=1)
        order = values.argsort(axis=1, kind='stable')
        distances[start:stop] = np.take_along_axis(values, order, axis=1)
        indices[start:stop] = np.take_along_axis(nearest, order, axis=1)
    return distances, indices


def privacy(original, synthetic, *, kinds=None, max_rows=1500, seed=42, quasi_identifiers=(), rare_count=5):
    """Exact full projected overlap plus sampled mixed-distance diagnostics."""
    checkpoint('synthetic-privacy')
    kinds = kinds or {name: infer(original[name]).kind for name in original}
    columns = [name for name in original if name in synthetic and kinds.get(name) not in (None, 'identifier')]
    if not columns:
        return {'evaluated_columns': [], 'formal_guarantee': None}
    reference = original[columns].astype(object)
    query = synthetic[columns].astype(object)
    indicator = '__mighty_merge__'
    while indicator in columns:
        indicator += '_'
    exact = query.merge(reference.drop_duplicates(), how='left', on=columns, indicator=indicator)
    matches = int((exact[indicator] == 'both').sum())
    if type(max_rows) is not int or not 2 <= max_rows <= 10000 or type(rare_count) is not int or rare_count < 1:
        raise ValueError('Invalid privacy sample size or rare count')
    rng = np.random.default_rng(seed)
    ref = original.iloc[rng.choice(len(original), min(len(original), max_rows), replace=False)]
    synth = synthetic.iloc[rng.choice(len(synthetic), min(len(synthetic), max_rows), replace=False)]
    encoded = _distance_encoding(ref, synth, columns, kinds)
    nearest, _ = _closest(encoded, len(synth), len(ref), min(2, len(ref)))
    distances, ratios, zero_second = nearest[:, 0], np.array([]), 0
    if nearest.shape[1] > 1:
        positive = nearest[:, 1] > 0
        ratios = nearest[positive, 0] / nearest[positive, 1]
        zero_second = int((~positive).sum())
    result = {'evaluated_columns': columns, 'exact_match_rows': matches, 'exact_match_rate': matches / len(query),
              'synthetic_duplicate_rows': int(query.duplicated().sum()), 'dcr': numeric_summary(np.asarray(distances)),
              'nndr': numeric_summary(np.asarray(ratios)), 'nndr_undefined_zero_second': zero_second,
              'reference_sample_rows': len(ref), 'synthetic_sample_rows': len(synth),
              'formal_guarantee': None}
    if quasi_identifiers:
        keys = list(quasi_identifiers)
        if len(set(keys)) != len(keys) or not set(keys) <= set(columns):
            raise ValueError('Select distinct evaluated columns as quasi-identifiers')
        size_column = indicator + '_count'
        while size_column in columns:
            size_column += '_'
        groups = reference.groupby(keys, dropna=False, observed=True).size().reset_index(name=size_column)
        rare = groups[groups[size_column] <= rare_count]
        result['rare_combinations'] = {
            'columns': keys, 'maximum_reference_count': rare_count, 'reference_combinations': len(rare),
            'synthetic_matches': len(query.merge(rare[keys].astype(object), on=keys, how='inner'))}
    return result



def disclosure_holdout(training, heldout, synthetic, *, kinds, seed=42, max_rows=1500,
                       membership=False, attribute=None):
    """Measure simple distance-based disclosure proxies against held-out data."""
    checkpoint('synthetic-privacy')
    rng = np.random.default_rng(seed)
    columns = [name for name in training if name in heldout and name in synthetic
               and kinds.get(name) not in (None, 'identifier')]
    if not columns:
        raise ValueError('Disclosure evaluation needs shared non-identifier columns')

    def subset(frame):
        return frame.iloc[rng.choice(len(frame), min(len(frame), max_rows), replace=False)]

    reference = subset(synthetic)
    member = subset(training)
    test = subset(heldout)
    report = {}
    if membership:
        query = pd.concat([member, test], ignore_index=True)
        values = _distance_encoding(reference, query, columns, kinds)
        distances, _ = _closest(values, len(query), len(reference))
        scores = -distances[:, 0]
        ranks = stats.rankdata(scores)
        auc = (ranks[:len(member)].sum() - len(member) * (len(member) + 1) / 2) / (len(member) * len(test))
        report['membership_distance_auc'] = {'roc_auc': float(auc), 'members': len(member),
                                              'nonmembers': len(test), 'synthetic_sample_rows': len(reference)}
    if attribute:
        target = attribute['target']
        features = attribute.get('features', [])
        task = attribute.get('task', 'classification')
        if (target not in columns or not features or target in features or not set(features) <= set(columns)
                or len(set(features)) != len(features) or task not in ('classification', 'regression')):
            raise ValueError('Choose a shared attribute target and distinct available predictor columns')
        known = reference[reference[target].notna()]
        unknown = test[test[target].notna()]
        if not len(known) or not len(unknown):
            raise ValueError('Attribute inference needs known target values in synthetic and held-out rows')
        encoded = _distance_encoding(known, unknown, features, kinds)
        _, neighbors = _closest(encoded, len(unknown), len(known))
        predictions = known[target].iloc[neighbors[:, 0]].to_numpy()
        actual = unknown[target].to_numpy()
        if task == 'classification':
            baseline = known[target].mode().iloc[0]
            scores = {'accuracy': float(np.mean(actual == predictions)),
                      'baseline_accuracy': float(np.mean(actual == baseline))}
        else:
            actual, predictions = actual.astype(float), predictions.astype(float)
            baseline = float(known[target].median())
            scores = {'mae': float(np.mean(np.abs(actual - predictions))),
                      'baseline_mae': float(np.mean(np.abs(actual - baseline)))}
        report['attribute_nearest_neighbor'] = {'target': target, 'features': features, 'task': task,
                                               'holdout_rows': len(unknown), **scores}
    return report


def predictive_utility(training, heldout, synthetic, *, target, task='classification', seed=42,
                       subgroups=None, exclude=()):
    """Fit independent preprocessing and predictors on real/synthetic training tables."""
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error, r2_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder
    except ImportError as error:
        raise ValueError('Predictive utility needs optional scikit-learn >= 1.4') from error
    from .rules import predicate

    checkpoint('synthetic-utility')
    if task not in ('classification', 'regression') or any(target not in table for table in (training, heldout, synthetic)):
        raise ValueError('Select an available prediction target and a valid task')
    features = [name for name in training if name != target and name not in exclude and name in synthetic and name in heldout]
    if not features:
        raise ValueError('No shared prediction features')
    numeric = [name for name in features if pd.api.types.is_numeric_dtype(training[name])]
    categorical = [name for name in features if name not in numeric]

    def features_of(frame):
        encoded = frame[features].copy()
        for name in numeric:
            encoded[name] = pd.to_numeric(encoded[name]).astype(float)
        for name in categorical:
            encoded[name] = encoded[name].astype('string').fillna('__MIGHTY_MISSING__').astype(str)
        return encoded

    def model(frame):
        checkpoint()
        valid = frame[frame[target].notna()]
        if task == 'classification' and valid[target].nunique() < 2 or len(valid) < 2:
            raise ValueError('Prediction training needs at least two rows and, for classification, two classes')
        transformer = ColumnTransformer([
            ('numeric', SimpleImputer(strategy='median', keep_empty_features=True), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', min_frequency=2), categorical)])
        estimator = RandomForestClassifier if task == 'classification' else RandomForestRegressor
        pipeline = make_pipeline(transformer, estimator(n_estimators=80, random_state=seed % 2**32, n_jobs=1))
        y = valid[target].astype(str if task == 'classification' else float)
        return pipeline.fit(features_of(valid), y)

    test = heldout[heldout[target].notna()].reset_index(drop=True)
    if len(test) < 2:
        raise ValueError('The real holdout must contain at least two known targets')
    actual = test[target].astype(str if task == 'classification' else float)

    def metrics(expected, predictions):
        if not len(expected):
            return {'rows': 0}
        if task == 'classification':
            return {'rows': len(expected), 'accuracy': float(accuracy_score(expected, predictions)),
                    'macro_f1': float(f1_score(expected, predictions, average='macro', zero_division=0))}
        return {'rows': len(expected), 'mae': float(mean_absolute_error(expected, predictions)),
                'rmse': float(root_mean_squared_error(expected, predictions)),
                'r2': float(r2_score(expected, predictions)) if len(expected) >= 2 else None}

    report = {'target': target, 'task': task, 'features': features, 'holdout_rows': len(test)}
    for name, frame in [('TRTR', training), ('TSTR', synthetic)]:
        predicted = model(frame).predict(features_of(test))
        report[name] = metrics(actual, predicted)
        report[name]['subgroups'] = {}
        for group, condition in (subgroups or {}).items():
            mask = predicate(test, condition).to_numpy()
            report[name]['subgroups'][group] = metrics(actual[mask], predicted[mask])
    checkpoint()
    return report
