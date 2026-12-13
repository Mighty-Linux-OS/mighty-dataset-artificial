# SPDX-License-Identifier: GPL-3.0-or-later
"""Detection and reviewable metadata for single tables."""
from dataclasses import dataclass, field
import re

import numpy as np
import pandas as pd
from pandas.api import types as pt

from operations import checkpoint
from .io import check_frame, scalar

KINDS = ('continuous', 'discrete', 'ordinal', 'nominal', 'binary', 'datetime', 'identifier', 'empty')
CATEGORICAL = ('ordinal', 'nominal', 'binary')
SENSITIVE = re.compile(r'(?:^|_)(name|nombre|surname|apellido|email|e_mail|phone|tel[eé]fono|address|direcci[oó]n|dni|ssn|passport|pasaporte|cuil|cuit|ip|mrn)(?:_|$)', re.I)
IDENTIFIER = re.compile(r'(?:^|_)(id|identifier|identificador|uuid|guid|record_id)(?:_|$)', re.I)


@dataclass
class Variable:
    name: str
    kind: str
    dtype: str
    description: str = ''
    categories: list | None = None
    bounds: list | None = None
    precision: int | None = None
    missing_codes: list = field(default_factory=list)
    sensitive: bool = False
    exclude: bool = False
    derived: dict | None = None
    output_name: str | None = None
    distribution: dict | None = None
    probabilities: list | None = None
    missing: dict | float | None = None
    method: str = 'empirical'


def infer(series: pd.Series) -> Variable:
    valid = series.dropna()
    name = series.name
    normalized = re.sub(r'[^\w]+', '_', re.sub(r'(?<=[a-z])(?=[A-Z])', '_', name))
    count = valid.nunique()
    sensitive = bool(SENSITIVE.search(normalized))
    categories = None
    if IDENTIFIER.search(normalized):
        kind = 'identifier'
    elif isinstance(series.dtype, pd.CategoricalDtype):
        kind = 'ordinal' if series.cat.ordered else 'nominal'
        categories = [scalar(x) for x in series.cat.categories]
    elif not count:
        kind = 'empty'
    elif pt.is_datetime64_any_dtype(series):
        kind = 'datetime'
    elif pt.is_bool_dtype(series):
        kind = 'binary'
        categories = [False, True]
    elif pt.is_numeric_dtype(series) and not pt.is_complex_dtype(series):
        if count <= 2:
            kind = 'binary'
        elif pt.is_integer_dtype(series):
            kind = 'discrete'
        elif count <= 10 and np.equal(valid.to_numpy(dtype=float) % 1, 0).all():
            kind = 'discrete'
        else:
            kind = 'continuous'
    else:
        kind = 'nominal' if count != 2 else 'binary'
    return Variable(name, kind, str(series.dtype), categories=categories, sensitive=sensitive)


def resolve(frame: pd.DataFrame, config: dict | None = None) -> list[Variable]:
    check_frame(frame)
    config = config or {}
    overrides = config.get('columns', {})
    if not isinstance(overrides, dict):
        raise ValueError('Metadata columns must be an object keyed by input name')
    variables = []
    for name in dict.fromkeys([*frame, *overrides]):
        checkpoint('synthetic-profile')
        spec = overrides.get(name, {})
        if not isinstance(spec, dict):
            raise ValueError(f'{name}: metadata must be an object')
        if name in frame:
            values = vars(infer(frame[name]))
        elif spec.get('derived'):
            values = vars(Variable(name, 'continuous', 'Float64'))
        else:
            raise ValueError(f'Unknown column: {name}')
        if 'name' in spec or set(spec) - values.keys():
            raise ValueError(f'{name}: unknown metadata field')
        variable = Variable(**(values | spec))
        if variable.kind not in KINDS:
            raise ValueError(f'{name}: unknown semantic type {variable.kind}')
        for key in ('sensitive', 'exclude'):
            if not isinstance(getattr(variable, key), bool):
                raise ValueError(f'{name}: {key} must be true or false')
        if variable.output_name is not None and (
                not isinstance(variable.output_name, str) or not variable.output_name.strip()):
            raise ValueError(f'{name}: output_name must be a nonempty string')
        if variable.precision is not None and (type(variable.precision) is not int or not 0 <= variable.precision <= 15):
            raise ValueError(f'{name}: precision must be an integer from 0 to 15')
        if not isinstance(variable.missing_codes, list):
            raise ValueError(f'{name}: missing_codes must be an array')
        if variable.method not in ('empirical', 'parametric'):
            raise ValueError(f'{name}: unknown generation method')
        if variable.categories is not None:
            if (not isinstance(variable.categories, list) or not variable.categories or
                    any(type(value) not in (str, int, float, bool) for value in variable.categories) or
                    len(set(variable.categories)) != len(variable.categories)):
                raise ValueError(f'{name}: categories must be distinct scalar values')
        if variable.bounds is not None and (
                not isinstance(variable.bounds, list) or len(variable.bounds) != 2 or
                variable.bounds[0] > variable.bounds[1]):
            raise ValueError(f'{name}: bounds must be [lower, upper]')
        variables.append(variable)
    names = [v.output_name or v.name for v in variables if not v.sensitive and not v.exclude]
    if len(set(names)) != len(names):
        raise ValueError('Output column names must be unique')
    return variables


def prepared(frame: pd.DataFrame, variable: Variable) -> pd.Series:
    series = frame[variable.name]
    if variable.missing_codes:
        series = series.mask(series.isin(variable.missing_codes))
    if variable.kind == 'datetime':
        series = pd.to_datetime(series, errors='raise').astype(variable.dtype)
    elif variable.kind in ('continuous', 'discrete'):
        series = pd.to_numeric(series, errors='raise').astype(variable.dtype)
        if not np.isfinite(series.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f'{variable.name}: clean infinite values before generation')
    if variable.categories is not None and not series.dropna().isin(variable.categories).all():
        raise ValueError(f'{variable.name}: observed values outside allowed categories')
    if variable.bounds is not None and variable.kind in ('datetime', 'discrete', 'continuous'):
        low, high = variable.bounds
        if variable.kind == 'datetime':
            low, high = pd.Timestamp(low), pd.Timestamp(high)
        if not series.dropna().between(low, high).all():
            raise ValueError(f'{variable.name}: configured bounds exclude observed values')
    return series


def describe(frame: pd.DataFrame, config: dict | None = None) -> dict:
    """Profile the table without exposing identifier or sensitive values."""
    from .quality import associations, numeric_summary

    variables = resolve(frame, config)
    report = {'rows': len(frame), 'columns': [], 'duplicates': int(frame.duplicated().sum()),
              'aggregation_notice': 'Column labels, counts and statistics may be sensitive.'}
    analysis = {}
    for variable in variables:
        checkpoint()
        if variable.name not in frame:
            continue
        series = prepared(frame, variable)
        count = int(series.nunique())
        item = {'name': variable.name, 'dtype': str(series.dtype), 'kind': variable.kind,
                'unique': count, 'missing': int(series.isna().sum()), 'constant': count == 1,
                'high_cardinality': count > 50 and count / len(series) >= .25,
                'identifier_candidate': variable.kind == 'identifier' or
                (count > 20 and count == series.count() and pt.is_string_dtype(series)),
                'sensitive': variable.sensitive, 'excluded': variable.exclude,
                'derived': bool(variable.derived)}
        if not (variable.sensitive or variable.exclude or variable.kind == 'identifier'):
            analysis[variable.name] = series
            if variable.kind in ('continuous', 'discrete'):
                numeric = series.dropna().to_numpy(dtype=float)
                item['statistics'] = numeric_summary(numeric)
                if len(numeric):
                    q1, q3 = np.quantile(numeric, [.25, .75])
                    iqr = q3 - q1
                    item['outliers_iqr'] = int(((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum())
            elif variable.kind == 'datetime' and count:
                item['range'] = [scalar(series.min()), scalar(series.max())]
            elif variable.kind in CATEGORICAL:
                item['frequencies'] = [{'value': scalar(key), 'count': int(n)}
                                       for key, n in series.value_counts().head(30).items()]
        report['columns'].append(item)
    data = pd.DataFrame(analysis, index=frame.index)
    kinds = {v.name: v.kind for v in variables}
    report['associations'] = associations(data, kinds)
    report['possible_derived_pairs'] = [[pair['left'], pair['right']] for pair in report['associations']
                                      if abs(pair.get('pearson') or 0) > .999 and pair['complete'] >= 10]
    return report
