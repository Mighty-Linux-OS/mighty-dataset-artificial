# SPDX-License-Identifier: GPL-3.0-or-later
"""Declarative predicates, derived columns and integrity checks."""
from graphlib import CycleError, TopologicalSorter
import operator

import numpy as np
import pandas as pd

COMPARATORS = {
    'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le,
    'gt': operator.gt, 'ge': operator.ge,
}


def predicate(frame: pd.DataFrame, rule: dict) -> pd.Series:
    if not isinstance(rule, dict):
        raise ValueError('Conditions must be objects')
    for key, identity, combine in (('all', True, operator.and_), ('any', False, operator.or_)):
        if key in rule:
            if not isinstance(rule[key], list) or set(rule) != {key}:
                raise ValueError(f'{key} requires a list of conditions')
            result = pd.Series(identity, index=frame.index)
            for part in rule[key]:
                result = combine(result, predicate(frame, part))
            return result
    if set(rule) == {'not'}:
        return ~predicate(frame, rule['not'])
    if set(rule) - {'column', 'op', 'value', 'other'} or 'column' not in rule:
        raise ValueError('A condition needs column, op and a value or other column')
    left = frame[rule['column']]
    op = rule.get('op', 'eq')
    if op == 'missing':
        return left.isna()
    if op == 'present':
        return left.notna()
    if ('value' in rule) == ('other' in rule):
        raise ValueError('Provide exactly one of value and other')
    if op == 'in':
        if not isinstance(rule.get('value'), list):
            raise ValueError('in requires a list of values')
        return left.isin(rule['value'])
    if op not in COMPARATORS:
        raise ValueError(f'Unsupported comparison: {op}')
    right = frame[rule['other']] if 'other' in rule else rule['value']
    if isinstance(right, str) and pd.api.types.is_datetime64_any_dtype(left):
        right = pd.Timestamp(right)
    valid = left.notna()
    if isinstance(right, pd.Series):
        valid &= right.notna()
    return (COMPARATORS[op](left, right).fillna(False) & valid).astype(bool)


def ordered(dependencies: dict[str, set[str]], available) -> list[str]:
    available = set(available)
    unknown = set().union(*dependencies.values()) - set(dependencies) - available
    if unknown:
        raise ValueError(f'Unknown dependencies: {", ".join(sorted(unknown))}')
    sorter = TopologicalSorter({key: sorted(values & dependencies.keys()) for key, values in dependencies.items()})
    try:
        return list(sorter.static_order())
    except CycleError as error:
        raise ValueError('Circular dependency: ' + ' → '.join(error.args[1])) from error


def condition_columns(rule: dict) -> set[str]:
    if 'all' in rule or 'any' in rule:
        return set().union(*(condition_columns(part) for part in rule.get('all', rule.get('any'))))
    if 'not' in rule:
        return condition_columns(rule['not'])
    return {rule[key] for key in ('column', 'other') if key in rule}


def apply_derived(frame: pd.DataFrame, formulas: dict) -> pd.DataFrame:
    operations = {'add', 'subtract', 'multiply', 'divide', 'power', 'sum', 'mean',
                  'min', 'max', 'days_between', 'age_years', 'classify'}
    deps = {}
    for name, formula in formulas.items():
        if not isinstance(formula, dict) or formula.get('op') not in operations:
            raise ValueError(f'{name}: unsupported derived operation')
        args = formula.get('args', [])
        if not isinstance(args, list) or any(
                isinstance(value, dict) and set(value) != {'column'} or
                not isinstance(value, (int, float, dict)) for value in args):
            raise ValueError(f'{name}: args must contain numbers or column references')
        dependency = {token['column'] for token in args if isinstance(token, dict)}
        if formula['op'] == 'classify':
            dependency |= condition_columns(formula['when'])
        deps[name] = dependency
    for name in ordered(deps, frame.columns):
        item = formulas[name]
        op = item['op']
        args = [frame[token['column']] if isinstance(token, dict) else token
                for token in item.get('args', [])]
        if op == 'classify':
            value = pd.Series(np.where(predicate(frame, item['when']), item['then'], item['else']),
                              index=frame.index)
        elif op in ('sum', 'mean', 'min', 'max'):
            if not args:
                raise ValueError(f'{name}: {op} requires inputs')
            components = pd.concat([pd.Series(arg, index=frame.index) for arg in args], axis=1)
            value = getattr(components, op)(axis=1, skipna=False)
        else:
            if len(args) != 2:
                raise ValueError(f'{name}: {op} requires two inputs')
            left, right = args
            if op in ('age_years', 'days_between'):
                left = pd.to_datetime(pd.Series(left, index=frame.index))
                right = pd.to_datetime(pd.Series(right, index=frame.index))
                if op == 'days_between':
                    value = (left - right).dt.total_seconds() / 86400
                else:
                    before_birthday = ((left.dt.month < right.dt.month) |
                                       ((left.dt.month == right.dt.month) & (left.dt.day < right.dt.day)))
                    value = (left.dt.year - right.dt.year - before_birthday).astype('Int64')
            else:
                with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                    action = {'add': operator.add, 'subtract': operator.sub, 'multiply': operator.mul,
                              'divide': np.divide, 'power': np.float_power}[op]
                    value = action(left, right)
        output = pd.Series(value, index=frame.index).replace([np.inf, -np.inf], np.nan)
        if 'precision' in item:
            output = output.round(item['precision'])
        frame[name] = output
    return frame


def violation(frame: pd.DataFrame, rule: dict) -> pd.Series:
    op = rule.get('type', 'predicate')
    if op == 'unique':
        names = rule['columns']
        if not isinstance(names, list) or not names or len(names) != len(set(names)):
            raise ValueError('Unique constraints require distinct column names')
        return frame[names].notna().all(axis=1) & frame.duplicated(names, keep='first')
    if op == 'sequence':
        columns = rule['group']
        group = columns[0] if len(columns) == 1 else columns
        ordered_frame = frame.sort_values(rule['order_by'], kind='stable')
        values = ordered_frame[rule['column']]
        previous = ordered_frame.groupby(group, sort=False, observed=True)[rule['column']].shift()
        bad = (values <= previous) if rule.get('strict') else (values < previous)
        return bad.fillna(False).reindex(frame.index)
    if op == 'range':
        series = frame[rule['column']]
        lower, upper = rule.get('min'), rule.get('max')
        if lower is None and upper is None:
            raise ValueError('Range constraints need a minimum or maximum')
        if pd.api.types.is_datetime64_any_dtype(series):
            lower = pd.Timestamp(lower) if lower is not None else None
            upper = pd.Timestamp(upper) if upper is not None else None
        if lower is not None and upper is not None and lower > upper:
            raise ValueError('Range minimum exceeds maximum')
        below = series.lt(lower) if lower is not None else False
        above = series.gt(upper) if upper is not None else False
        return (series.notna() & (below | above)).fillna(False)
    if op not in ('predicate', 'required'):
        raise ValueError(f'Unsupported constraint: {op}')
    required = (frame[rule['column']].notna() if op == 'required' else predicate(frame, rule['assert']))
    applies = predicate(frame, rule.get('when', {'all': []}))
    return applies & ~required


def violations(frame: pd.DataFrame, rules: list[dict]) -> list[int]:
    return [int(violation(frame, rule).sum()) for rule in rules]


def apply_constraints(frame: pd.DataFrame, rules: list[dict], formulas: dict) -> tuple[pd.Series, dict]:
    rejected = pd.Series(False, index=frame.index)
    repaired = rejected.copy()
    observed = []
    for rule in rules:
        bad = violation(frame, rule)
        action = rule.get('action', 'reject')
        if action not in ('stop', 'repair', 'reject', 'warn'):
            raise ValueError(f'Unknown constraint action: {action}')
        observed.append(int(bad.sum()))
        if not bad.any():
            continue
        if action == 'stop':
            raise ValueError(f"Constraint failed: {rule.get('name', rule.get('type', 'predicate'))}")
        if action == 'repair':
            for name, value in rule['set'].items():
                if name in formulas or name not in frame:
                    raise ValueError(f'Cannot directly repair {name}')
                frame.loc[bad, name] = frame.loc[bad, value['column']] if isinstance(value, dict) else value
            apply_derived(frame, formulas)
            repaired |= bad
        elif action == 'reject':
            rejected |= bad
    # A later repair can affect an earlier constraint.
    for rule in rules:
        action = rule.get('action', 'reject')
        if action != 'warn':
            bad = violation(frame, rule)
            if action == 'stop' and bad.any():
                raise ValueError('A repair violated a stop constraint')
            rejected |= bad
    return rejected, {'observed': observed, 'repaired': int(repaired.sum())}
