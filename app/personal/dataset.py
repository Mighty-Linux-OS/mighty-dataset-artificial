#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Local schema-based mock data; no row sampling, model training or network."""
import argparse
import inspect
import json
import math
from pathlib import Path
import os
import tempfile
import shutil

import numpy as np
import pandas as pd
from pandas.api import types as pt

FORMATS = ('.csv', '.tsv', '.xlsx', '.parquet')


def read_frame(path, sheet=0, separator=None, decimal='.', strings=(), dates=()):
    path = Path(path)
    if path.suffix.lower() in ('.csv', '.tsv'):
        frame = pd.read_csv(path, sep=separator or ('\t' if path.suffix.lower() == '.tsv' else ','),
                            decimal=decimal, dtype={n: 'string' for n in strings},
                            dtype_backend='numpy_nullable')
    elif path.suffix.lower() == '.xlsx':
        frame = pd.read_excel(path, sheet_name=sheet, dtype={n: 'string' for n in strings},
                              dtype_backend='numpy_nullable', engine='openpyxl')
    elif path.suffix.lower() == '.parquet': frame = pd.read_parquet(path)
    else: raise ValueError('Supported inputs: CSV, TSV, XLSX, Parquet')
    if not frame.columns.is_unique or any(not isinstance(c, str) for c in frame.columns):
        raise ValueError('Column names must be unique strings')
    for name in dates:
        if name not in frame: raise ValueError('Unknown date column: ' + name)
        frame[name] = pd.to_datetime(frame[name], errors='raise')
    for name in strings:
        if name not in frame: raise ValueError('Unknown string column: ' + name)
        frame[name] = frame[name].astype('string')
    return frame


def native(value):
    return value.item() if isinstance(value, np.generic) else value


def profile(frame, rules=None):
    rules = rules or {}
    allowed_rules = {'ids', 'ordered', 'equal', 'within', 'preserve_labels', 'bounds', 'categories', 'continuous'}
    if set(rules) - allowed_rules: raise ValueError('Unknown rule; see documentation')
    for key in ('ids', 'preserve_labels', 'categories', 'continuous'):
        if not set(rules.get(key, [])) <= set(frame): raise ValueError('Unknown column in ' + key)
    for name in rules.get('bounds', {}):
        if name not in frame: raise ValueError('Unknown column in bounds')
    schema = {'version': 1, 'rows': len(frame), 'columns': [], 'rules': rules,
              'notice': 'Synthetic values, not anonymisation. Names, bounds and chosen labels are metadata: review before sharing.'}
    if not len(frame) or not len(frame.columns): raise ValueError('An empty table cannot define response ranges')
    for name in frame:
        series = frame[name]; valid = series.dropna()
        item = {'name': name, 'dtype': str(series.dtype), 'missing': int(series.isna().sum()),
                'nullable': bool(series.isna().any())}
        if valid.empty:
            item['kind'] = 'empty'
        elif isinstance(series.dtype, pd.CategoricalDtype):
            original = list(series.cat.categories)
            numeric = all(isinstance(x, (int,float,np.number)) for x in original)
            if not numeric and not all(isinstance(x,str) for x in original):
                raise ValueError('Unsupported category domain: '+name)
            keep = numeric or name in rules.get('preserve_labels', [])
            item.update(kind='category', values=[native(x) for x in original] if keep else
                        [f'category_{i+1}' for i in range(len(original))],
                        ordered=bool(series.cat.ordered), labels_preserved=keep)
        elif pt.is_bool_dtype(series):
            item.update(kind='bool', values=[bool(x) for x in valid.unique()])
        elif pt.is_datetime64_any_dtype(series):
            item.update(kind='datetime', low=valid.min().isoformat(), high=valid.max().isoformat(),
                        timezone=str(series.dt.tz) if series.dt.tz is not None else None)
        elif pt.is_numeric_dtype(series):
            values = valid.to_numpy(dtype='float64')
            if not np.isfinite(values).all(): raise ValueError('Infinity needs an explicit cleaning decision: ' + name)
            integer = pt.is_integer_dtype(series)
            low, high = native(valid.min()), native(valid.max())
            bounds = rules.get('bounds', {}).get(name, [low, high])
            if len(bounds) != 2 or bounds[0] > low or bounds[1] < high:
                raise ValueError('Bounds must contain all observed nonmissing values: ' + name)
            if integer and any(int(x) != x for x in bounds): raise ValueError('Integer bounds must be integers')
            if integer and (bounds[0] < -(2**63) or bounds[1] >= 2**63 - 1):
                raise ValueError('Integer ranges beyond signed int64 require explicit string conversion')
            item.update(kind='int' if integer else 'float', low=bounds[0], high=bounds[1])
            if name in rules.get('categories', []) or (integer and valid.nunique() <= 20 and name not in rules.get('ids', []) and name not in rules.get('continuous', []) and name not in rules.get('bounds', {})):
                item['values'] = sorted(native(x) for x in valid.unique())
        elif isinstance(series.dtype, pd.CategoricalDtype) or pt.is_string_dtype(series) or series.dtype == 'object':
            if not all(isinstance(x, str) for x in valid):
                raise ValueError('Mixed/object types must be converted explicitly: ' + name)
            count = valid.nunique()
            categorical = isinstance(series.dtype, pd.CategoricalDtype) or name in rules.get('categories', []) or count <= 20
            item.update(kind='category' if categorical else 'text')
            if categorical:
                original = list(series.cat.categories) if isinstance(series.dtype, pd.CategoricalDtype) else list(valid.unique())
                keep = name in rules.get('preserve_labels', [])
                item['values'] = original if keep else [f'category_{i+1}' for i in range(len(original))]
                item['ordered'] = bool(series.cat.ordered) if isinstance(series.dtype, pd.CategoricalDtype) else False
                item['labels_preserved'] = keep
        else: raise ValueError('Unsupported type for ' + name + ': ' + str(series.dtype))
        if name in rules.get('ids', []):
            if item['kind'] not in ('int', 'float', 'text', 'category'):
                raise ValueError('IDs must be numeric or strings: ' + name)
            # Preserve repetition/group structure using anonymous integer codes only.
            item['groups'] = pd.factorize(series, sort=False)[0].tolist()
            item.pop('values', None)
        schema['columns'].append(item)
    names = set(frame)
    for key in ('ordered', 'equal'):
        for pair in rules.get(key, []):
            if len(pair) != 2 or not set(pair) <= names or pair[0] == pair[1]:
                raise ValueError('Relationships require two distinct known columns')
    for child, parent in rules.get('within', {}).items():
        if child not in names or parent not in rules.get('ids', []):
            raise ValueError('within requires a known child and a declared ID parent')
    # Fail before publication if rules cannot be satisfied.
    generate(schema, seed=0)
    return schema


def generate(schema, seed=20261020, rows=None):
    """Recreate a pandas DataFrame from metadata only; embedded in standalone script."""
    rng = np.random.default_rng(seed)
    n = schema['rows'] if rows is None else int(rows)
    if n < 1 or n > 1000000: raise ValueError('Rows must be between 1 and 1,000,000')
    result, specs, masks = {}, {}, {}
    for item in schema['columns']:
        name, kind = item['name'], item['kind'];specs[name] = item
        count = int(round(item['missing'] * n / schema['rows']))
        mask = np.zeros(n, dtype=bool)
        if count: mask[rng.choice(n, count, replace=False)] = True
        masks[name] = mask
        if kind == 'empty': data = [pd.NA] * n
        elif 'groups' in item:
            original = item['groups']
            if n != schema['rows']: raise ValueError('Grouped IDs require the original row count to preserve group structure')
            groups = np.array(original); k = int(groups.max()) + 1
            if kind in ('int', 'float'):
                low, high = item['low'], item['high']
                if kind == 'int':
                    width = int(high) - int(low) + 1
                    if width < k: raise ValueError('ID range cannot represent all groups')
                    # choice(range) without materialising a huge response domain.
                    chosen = set()
                    while len(chosen) < k: chosen.add(int(rng.integers(int(low), int(high) + 1)))
                    values = list(chosen);rng.shuffle(values)
                else:
                    if low == high and k > 1: raise ValueError('Insufficient distinct ID values')
                    values = np.linspace(low, high, k).tolist();rng.shuffle(values)
            else: values = [f'synthetic_id_{i+1:06d}' for i in range(k)]
            data = [values[g] if g >= 0 else pd.NA for g in groups]
            masks[name] = groups < 0
        elif 'values' in item: data = rng.choice(item['values'], n).tolist()
        elif kind == 'int': data = rng.integers(int(item['low']), int(item['high']) + 1, size=n).tolist()
        elif kind == 'float': data = rng.uniform(item['low'], item['high'], size=n).tolist()
        elif kind == 'datetime':
            lo, hi = pd.Timestamp(item['low']).value, pd.Timestamp(item['high']).value
            if hi == np.iinfo(np.int64).max: raise ValueError('Date upper bound out of range')
            data = pd.to_datetime(rng.integers(lo, hi+1, size=n), utc=bool(item.get('timezone')))
            if item.get('timezone'): data = data.tz_convert(item['timezone'])
        else: data = [f'synthetic_{index+1:06d}' for index in range(n)]
        # Categories from Parquet retain categorical type and declared order.
        if item['dtype'] == 'category' and kind != 'empty':
            series = pd.Series(pd.Categorical(data, categories=item.get('values'), ordered=item.get('ordered', False)))
        elif kind == 'int': series = pd.Series(data, dtype='Int64')
        elif kind == 'bool': series = pd.Series(data, dtype='boolean')
        else: series = pd.Series(data)
        series.loc[masks[name]] = pd.NaT if kind == 'datetime' else pd.NA
        result[name] = series
    frame = pd.DataFrame(result)
    rules = schema.get('rules', {})
    for child, parent in rules.get('within', {}).items():
        groups = specs[parent]['groups']
        for group in set(groups) - {-1}:
            indices = [i for i, code in enumerate(groups) if code == group and not masks[child][i]]
            if indices: frame.loc[indices, child] = frame.loc[indices[0], child]
    for left, right in rules.get('equal', []):
        if not np.array_equal(masks[left], masks[right]):
            # Equality includes missingness: require matching missing counts, then use one mask.
            if specs[left]['missing'] != specs[right]['missing']:
                raise ValueError('Equal columns require matching missing counts')
        frame[right] = frame[left].copy();masks[right] = masks[left].copy()
    for left, right in rules.get('ordered', []):
        a, b = specs[left], specs[right]
        if a['kind'] not in ('int','float','datetime') or b['kind'] != a['kind']:
            raise ValueError('Ordered columns must share numeric/date kind')
        if 'values' in a or 'values' in b: raise ValueError('Ordered discrete responses need an explicit domain design')
        low_b = pd.Timestamp(b['low']) if a['kind']=='datetime' else b['low']
        high_b = pd.Timestamp(b['high']) if a['kind']=='datetime' else b['high']
        low_a = pd.Timestamp(a['low']) if a['kind']=='datetime' else a['low']
        if low_a > high_b: raise ValueError('Ordered ranges are incompatible')
        both = frame[left].notna() & frame[right].notna()
        for index in frame.index[both]:
            if frame.at[index,left] > high_b: frame.at[index,left] = high_b
            if frame.at[index,right] < frame.at[index,left]: frame.at[index,right] = max(low_b,frame.at[index,left])
    for name, item in specs.items():
        kind = item['kind']
        if kind == 'empty':
            dtype = item['dtype']
            if dtype.startswith('datetime'): frame[name] = pd.Series(pd.NaT, index=range(n), dtype=dtype)
            elif dtype == 'category': frame[name] = pd.Series(pd.Categorical([None]*n))
            elif dtype != 'object':
                try:
                    if dtype.startswith('float'): frame[name] = pd.Series(np.nan, index=range(n), dtype=dtype)
                    else: frame[name] = pd.Series(pd.NA, index=range(n), dtype=dtype)
                except (ValueError, TypeError): raise ValueError('Cannot preserve all-missing dtype: '+name)
        elif kind == 'datetime': frame[name] = pd.to_datetime(frame[name])
        elif kind in ('int','float','bool'):
            try: frame[name] = frame[name].astype(item['dtype'])
            except (ValueError, TypeError):
                frame[name] = frame[name].astype({'int':'Int64','float':'Float64','bool':'boolean'}[kind])
        elif item['dtype'] != 'category': frame[name] = frame[name].astype('string' if item['dtype'].startswith('string') else 'object')
        if int(frame[name].isna().sum()) != int(round(item['missing'] * n / schema['rows'])):
            raise ValueError('A relationship changed the missing count: ' + name)
        valid = frame[name].dropna()
        if kind in ('int','float') and len(valid):
            if (valid < item['low']).any() or (valid > item['high']).any(): raise ValueError('Relationship violates bounds: '+name)
            if 'values' in item and not valid.isin(item['values']).all(): raise ValueError('Relationship violates response domain: '+name)
    # Recheck all constraints: incompatible/cyclic rules must not silently win.
    for left,right in rules.get('equal',[]):
        if not frame[left].equals(frame[right]): raise ValueError('Conflicting equality rules')
    for left,right in rules.get('ordered',[]):
        valid=frame[left].notna() & frame[right].notna()
        if (frame.loc[valid,left] > frame.loc[valid,right]).any(): raise ValueError('Conflicting order rules')
    for child,parent in rules.get('within',{}).items():
        if (frame.groupby(parent)[child].nunique(dropna=True)>1).any(): raise ValueError('Conflicting within-group rules')
    return frame


def validate(schema, frame):
    """Independent checks against the reviewed schema, without requiring source rows."""
    checks = []
    def check(column, rule, ok, detail=''):
        checks.append({'column':column, 'check':rule, 'ok':bool(ok), 'detail':detail})
    names = [item['name'] for item in schema['columns']]
    check('', 'columns', list(frame.columns)==names)
    check('', 'rows', len(frame)>0)
    if list(frame.columns)!=names:
        return {'ok':False,'checks':checks,'issues':[c for c in checks if not c['ok']]}
    for item in schema['columns']:
        name, kind = item['name'], item['kind'];series=frame[name];valid=series.dropna()
        expected_missing = int(round(item['missing']*len(frame)/schema['rows']))
        check(name,'missing',series.isna().sum()==expected_missing,
              f"expected={expected_missing}; actual={int(series.isna().sum())}")
        check(name,'dtype',str(series.dtype)==item['dtype'],f"expected={item['dtype']}; actual={series.dtype}")
        if kind in ('int','float'):
            try:
                numeric=pd.to_numeric(valid,errors='raise')
                check(name,'range',numeric.between(item['low'],item['high']).all())
                check(name,'finite',np.isfinite(numeric.to_numpy(dtype='float64')).all())
            except (TypeError,ValueError):check(name,'range',False)
        elif kind=='datetime':
            try:check(name,'range',valid.between(pd.Timestamp(item['low']),pd.Timestamp(item['high'])).all())
            except (TypeError,ValueError):check(name,'range',False)
        elif kind=='empty':check(name,'all_missing',series.isna().all())
        if 'values' in item:check(name,'response_domain',valid.isin(item['values']).all())
        if item['dtype']=='category':
            check(name,'category_order',isinstance(series.dtype,pd.CategoricalDtype) and bool(series.cat.ordered)==bool(item.get('ordered',False)))
        if 'groups' in item:
            codes=pd.factorize(series,sort=False)[0].tolist()
            check(name,'id_groups',codes==item['groups'])
    rules=schema.get('rules',{})
    for left,right in rules.get('equal',[]):check(left,'equal:'+right,frame[left].equals(frame[right]))
    for left,right in rules.get('ordered',[]):
        valid=frame[left].notna() & frame[right].notna()
        try:check(left,'ordered:'+right,(frame.loc[valid,left]<=frame.loc[valid,right]).all())
        except (TypeError,ValueError):check(left,'ordered:'+right,False)
    for child,parent in rules.get('within',{}).items():
        check(child,'within:'+parent,(frame.groupby(parent,observed=True)[child].nunique(dropna=True)<=1).all())
    return {'ok':all(c['ok'] for c in checks),'checks':checks,'issues':[c for c in checks if not c['ok']]}


def write_frame(frame, output):
    output = Path(output)
    if output.exists() or output.is_symlink(): raise FileExistsError('Output already exists')
    suffix = output.suffix.lower()
    if suffix in ('.csv', '.tsv'):
        frame.to_csv(output, index=False, sep='\t' if suffix=='.tsv' else ',')
    elif suffix == '.xlsx':
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            frame.to_excel(writer, index=False)
            # A text label beginning '=' must stay text rather than become an Excel formula.
            for row in writer.sheets['Sheet1']:
                for cell in row:
                    if cell.data_type == 'f': cell.data_type = 's'
    elif suffix == '.parquet': frame.to_parquet(output, index=False, engine='pyarrow')
    else: raise ValueError('Choose CSV, TSV, XLSX or Parquet output')


def export_mock(schema, destination, seed=20261020, rows=None, format='.csv'):
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError('Choose a new output directory')
    if format not in FORMATS: raise ValueError('Unsupported output format')
    frame = generate(schema, seed, rows)
    report = validate(schema, frame)
    if not report['ok']: raise ValueError('Synthetic validation failed: '+str(report['issues']))
    # Stage all outputs together, publish only after successful generation and write.
    tmp = Path(tempfile.mkdtemp(prefix='.mighty-mock-', dir=destination.parent));tmp.chmod(0o700)
    try:
        source = '#!/usr/bin/env python3\n# SPDX-License-Identifier: GPL-3.0-or-later\n# SYNTHETIC DATA - review schema metadata before sharing. No source file required.\n'
        source += 'import json\nimport argparse\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\n\n'
        source += inspect.getsource(generate) + '\n\n' + inspect.getsource(validate) + '\n\n' + inspect.getsource(write_frame)
        source += '\nSCHEMA = json.loads(' + repr(json.dumps(schema, ensure_ascii=False)) + ')\n'
        source += f'''\nif __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic data without the original file')
    parser.add_argument('--output', type=Path, default=Path('synthetic{format}'))
    parser.add_argument('--seed', type=int, default={int(seed)})
    parser.add_argument('--rows', type=int, default={len(frame)})
    args = parser.parse_args()
    df = generate(SCHEMA, args.seed, args.rows)
    if not validate(SCHEMA, df)['ok']: raise SystemExit('Generated data failed schema validation')
    write_frame(df, args.output)
'''
        (tmp / 'recreate.py').write_text(source)
        (tmp / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        (tmp / 'schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2)+'\n')
        (tmp / 'README.txt').write_text('SYNTHETIC DATA / DATOS ARTIFICIALES\n'
            'No real records are sampled. Column names, ranges, group structure and explicitly retained labels are metadata.\n'
            'Review before sharing: this is not a guarantee of anonymisation.\n'
            'Dependencies: pandas, numpy; openpyxl for XLSX, pyarrow for Parquet.\n'
            'Recreate with: python3 recreate.py --output new-data.csv\n'
            'CSV/TSV do not store dtypes; XLSX has limited type fidelity. schema.json records the inferred types.\n')
        write_frame(frame, tmp / ('synthetic' + format))
        for p in tmp.iterdir(): p.chmod(0o600)
        # rename is atomic on this filesystem; destination must not preexist.
        if destination.exists(): raise FileExistsError('Destination appeared while generating')
        tmp.rename(destination)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)
    return {'rows': len(frame), 'columns': len(frame.columns), 'validation': report, 'destination': str(destination)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path);p.add_argument('--rules', type=Path)
    p.add_argument('--sheet', default='0');p.add_argument('--separator');p.add_argument('--decimal', default='.')
    p.add_argument('--strings', default='');p.add_argument('--dates', default='')
    p.add_argument('--output', type=Path);p.add_argument('--format', choices=FORMATS, default='.csv')
    p.add_argument('--rows', type=int);p.add_argument('--seed', type=int, default=20261020)
    p.add_argument('--reviewed', action='store_true', help='Confirm schema metadata was reviewed before export')
    args = p.parse_args()
    rules = json.loads(args.rules.read_text()) if args.rules else {}
    frame = read_frame(args.input, int(args.sheet) if args.sheet.isdigit() else args.sheet,
                       args.separator, args.decimal, [n for n in args.strings.split(',') if n],
                       [n for n in args.dates.split(',') if n])
    schema = profile(frame, rules)
    if args.output:
        if not args.reviewed: p.error('First inspect the schema without --output, then use --reviewed')
        print(json.dumps(export_mock(schema, args.output, args.seed, args.rows, args.format)))
    else: print(json.dumps(schema, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try: main()
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as error:
        raise SystemExit(str(error))
