# SPDX-License-Identifier: GPL-3.0-or-later
"""Empirical joint missingness conditioned on observed group labels."""
import numpy as np
import pandas as pd

from operations import checkpoint
from .io import scalar

MIN_GROUP_ROWS = 30
AUTO_MAX_LEVELS = 12
AUTO_MIN_EFFECT = .05


def group_indices(data, columns):
    if len(columns) == 1:
        indices = data.groupby(columns[0], sort=False, observed=True, dropna=True).indices
        return {(key,): positions for key, positions in indices.items()}
    return data.groupby(columns, sort=False, observed=True, dropna=True).indices


def _automatic(data, candidates, masks, minimum):
    overall = masks.mean(axis=0)
    best, selected = AUTO_MIN_EFFECT, None
    for name in candidates:
        checkpoint()
        series = data[name]
        levels = series.nunique()
        if series.isna().any() or not 2 <= levels <= AUTO_MAX_LEVELS:
            continue
        groups = list(group_indices(data, [name]).values())
        support = np.asarray([len(index) for index in groups])
        if support.min() < minimum:
            continue
        rates = np.stack([masks[index].mean(axis=0) for index in groups])
        spread = np.average((rates - overall) ** 2, axis=0, weights=support)
        # Remove the expected sampling variation under equal group rates.
        noise = overall * (1 - overall) * (len(groups) - 1) / len(masks)
        score = float(np.sqrt(np.maximum(spread - noise, 0).max()))
        if score > best:
            best, selected = score, name
    return [selected] if selected is not None else []


def fit_patterns(data, policy, candidates, options):
    columns = options.get('missing_by')
    minimum = options.get('missing_group_min_rows', MIN_GROUP_ROWS)
    if type(minimum) is not int or minimum < 2:
        raise ValueError('missing_group_min_rows must be an integer of at least 2')
    if policy != 'conditional' and ('missing_by' in options or 'missing_group_min_rows' in options):
        raise ValueError('Group missingness options require the conditional missing_policy')
    if columns is not None and (
            not isinstance(columns, list) or not columns or any(
                not isinstance(name, str) for name in columns) or len(set(columns)) != len(columns)):
        raise ValueError('missing_by must list distinct grouping column names')
    if columns is not None:
        for name in columns:
            if name not in candidates or data[name].isna().any():
                raise ValueError(f'{name}: group columns must be complete categorical or discrete training variables')
    if not len(data.columns) or policy not in ('joint', 'conditional'):
        return None, None
    masks = data.isna().to_numpy()
    observed, location, counts = np.unique(masks, axis=0, return_counts=True, return_inverse=True)
    location = location.reshape(-1)
    patterns = {'masks': observed.tolist(), 'counts': counts.tolist()}
    if policy == 'joint':
        return patterns, None
    selection = 'specified' if columns is not None else 'automatic'
    if columns is None:
        columns = _automatic(data, candidates, masks, minimum) if len(counts) > 1 else []
    fitted = []
    if columns and len(counts) > 1:
        for key, index in group_indices(data, columns).items():
            checkpoint()
            if len(index) < minimum:
                continue
            used, weights = np.unique(location[index], return_counts=True)
            fitted.append({'key': [scalar(value) for value in key], 'indices': used.tolist(),
                           'counts': weights.tolist()})
    support = sum(sum(group['counts']) for group in fitted)
    return patterns, {'columns': columns, 'groups': fitted, 'selection': selection, 'minimum_rows': minimum,
                      'fallback_reference_rows': len(data) - support}


def conditional_choices(conditioning, frame, choices, rng):
    """Replace the global draw for rows belonging to an estimated group."""
    if not conditioning or not conditioning['groups']:
        return
    fitted = {tuple(group['key']): group for group in conditioning['groups']}
    for key, index in group_indices(pd.DataFrame(frame, copy=False), conditioning['columns']).items():
        checkpoint()
        group = fitted.get(key)
        if group is not None:
            counts = np.asarray(group['counts'], dtype=float)
            choices[index] = rng.choice(group['indices'], len(index), p=counts / counts.sum())


def validate_conditioning(conditioning, columns, pattern_count):
    by = conditioning['columns']
    if not isinstance(by, list) or len(set(by)) != len(by) or not set(by) <= set(columns):
        raise ValueError('Invalid model missingness group columns')
    if (type(conditioning['minimum_rows']) is not int or conditioning['minimum_rows'] < 2
            or type(conditioning['fallback_reference_rows']) is not int or conditioning['fallback_reference_rows'] < 0
            or conditioning['selection'] not in ('automatic', 'specified')):
        raise ValueError('Invalid model missingness group settings')
    seen = set()
    for group in conditioning['groups']:
        key, indices = group['key'], group['indices']
        weights = np.asarray(group['counts'], dtype=float)
        if (not isinstance(key, list) or not by or len(key) != len(by)
                or any(type(value) not in (int, float, str, bool) for value in key)
                or tuple(key) in seen or not isinstance(indices, list) or not indices
                or any(type(index) is not int or index < 0 or index >= pattern_count for index in indices)
                or len(set(indices)) != len(indices) or weights.shape != (len(indices),)
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError('Invalid model conditional missingness frequencies')
        seen.add(tuple(key))
