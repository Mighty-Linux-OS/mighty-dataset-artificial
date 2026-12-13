# SPDX-License-Identifier: GPL-3.0-or-later
"""Local table and configuration I/O with exclusive publication."""
from collections.abc import Callable
import csv
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

from dataset import FORMATS as LEGACY_FORMATS, write_frame as write_legacy
from operations import checkpoint, publish

FORMATS = (*LEGACY_FORMATS, '.json', '.feather', '.arrow', '.sqlite', '.sav', '.dta', '.sas7bdat', '.xpt')
SCIENTIFIC = {'.sav': 'sav', '.dta': 'dta', '.sas7bdat': 'sas7bdat', '.xpt': 'xport'}


def scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT or isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def json_text(data) -> str:
    return json.dumps(data, default=scalar, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def read_config(path: Path) -> dict:
    path = Path(path)
    with path.open(encoding='utf-8') as stream:
        if path.suffix.lower() in ('.yaml', '.yml'):
            import yaml
            value = yaml.safe_load(stream)
        else:
            value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError('Expected a configuration object')
    return value


def check_frame(frame: pd.DataFrame, *, allow_empty=False) -> None:
    if not len(frame.columns) or not allow_empty and frame.empty:
        raise ValueError('The dataset must contain rows and columns')
    if not frame.columns.is_unique or any(not isinstance(name, str) or not name.strip() for name in frame):
        raise ValueError('Column names must be unique nonempty strings')


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _readstat():
    try:
        import pyreadstat
    except ImportError as error:
        raise ValueError('This format needs the optional pyreadstat dependency') from error
    return pyreadstat


def read_table(path: Path, *, encoding=None, separator=None, decimal='.', sheet=0,
               dates=(), date_format=None, strings=(), table=None) -> pd.DataFrame:
    checkpoint('synthetic-import')
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'Choose a local dataset file: {path}')
    suffix = path.suffix.lower()
    types = dict.fromkeys(strings, 'string')
    if suffix in ('.csv', '.tsv'):
        encoding = encoding or 'utf-8-sig'
        delimiter = separator or ('\t' if suffix == '.tsv' else ',')
        if delimiter == r'\t':
            delimiter = '\t'
        if len(delimiter) != 1:
            raise ValueError('Provide a one-character CSV or TSV separator')
        with path.open(encoding=encoding, newline='') as stream:
            header = next((row for row in csv.reader(stream, delimiter=delimiter) if row), [])
        if not header or len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise ValueError('Column names must be unique nonempty strings')
        frame = pd.read_csv(path, sep=delimiter,
                            encoding=encoding, decimal=decimal, dtype=types,
                            keep_default_na=False, na_values=[''], dtype_backend='numpy_nullable')
    elif suffix == '.xlsx':
        with pd.ExcelFile(path, engine='openpyxl') as book:
            header = pd.read_excel(book, sheet_name=sheet, header=None, nrows=1)
            if header.empty:
                raise ValueError('The spreadsheet sheet has no header')
            check_frame(pd.DataFrame(columns=header.iloc[0].tolist()), allow_empty=True)
            frame = pd.read_excel(book, sheet_name=sheet, dtype=types, decimal=decimal,
                                  dtype_backend='numpy_nullable')
    elif suffix == '.parquet':
        frame = pd.read_parquet(path, engine='pyarrow')
    elif suffix in ('.arrow', '.feather'):
        frame = pd.read_feather(path)
    elif suffix == '.json':
        with path.open(encoding=encoding or 'utf-8') as stream:
            data = json.load(stream)
        if isinstance(data, dict) and {'schema', 'data'} <= data.keys():
            frame = pd.read_json(path, orient='table', encoding=encoding or 'utf-8')
        elif isinstance(data, list) and all(isinstance(row, dict) for row in data):
            frame = pd.DataFrame(data).convert_dtypes()
        else:
            raise ValueError('JSON must contain records or a pandas table with schema')
    elif suffix == '.sqlite':
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as connection:
            tables = [row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            if table is None and len(tables) == 1:
                table = tables[0]
            if table not in tables:
                raise ValueError(f'Select a SQLite table from: {", ".join(tables)}')
            frame = pd.read_sql_query('SELECT * FROM ' + _identifier(table), connection,
                                      dtype_backend='numpy_nullable')
    elif suffix in SCIENTIFIC:
        reader = getattr(_readstat(), 'read_' + SCIENTIFIC[suffix])
        options = {'encoding': encoding} if encoding else {}
        if suffix in ('.sav', '.dta', '.sas7bdat'):
            options['user_missing'] = True
        frame, meta = reader(str(path), **options)
        frame.attrs['scientific_format'] = suffix
        frame.attrs['scientific_metadata'] = {
            key: getattr(meta, key, None) for key in
            ('column_names_to_labels', 'variable_value_labels', 'original_variable_types',
             'missing_ranges', 'missing_user_values')}
    else:
        raise ValueError(f'Unsupported input format: {suffix}')
    check_frame(frame)
    for name in strings:
        frame[name] = frame[name].astype('string')
    for name in dates:
        frame[name] = pd.to_datetime(frame[name], format=date_format, errors='raise')
    checkpoint()
    return frame


def write_private(path: Path, writer: Callable[[Path], None]) -> None:
    """Write in a private sibling directory and publish without replacing a file."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Output already exists: {path}')
    with tempfile.TemporaryDirectory(prefix='.mighty-synthetic-', dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        writer(candidate)
        candidate.chmod(0o600)
        checkpoint()
        publish(candidate, path)


def write_config(path: Path, data: dict) -> None:
    path = Path(path)
    if path.suffix.lower() in ('.yaml', '.yml'):
        import yaml
        content = yaml.safe_dump(json.loads(json_text(data)), allow_unicode=True, sort_keys=False)
    else:
        content = json_text(data)
    write_private(path, lambda file: file.write_text(content, encoding='utf-8'))


def write_table(frame: pd.DataFrame, path: Path, *, table='synthetic') -> None:
    checkpoint('synthetic-export')
    check_frame(frame, allow_empty=True)

    def write(file):
        suffix = file.suffix.lower()
        if suffix in LEGACY_FORMATS:
            write_legacy(frame, file)
        elif suffix == '.json':
            frame.to_json(file, orient='table', index=False, date_format='iso', date_unit='ns',
                          force_ascii=False, double_precision=15)
        elif suffix in ('.arrow', '.feather'):
            frame.reset_index(drop=True).to_feather(file)
        elif suffix == '.sqlite':
            with sqlite3.connect(file) as connection:
                frame.to_sql(table, connection, index=False)
        elif suffix in SCIENTIFIC:
            writer = getattr(_readstat(), 'write_' + SCIENTIFIC[suffix], None)
            if writer is None:
                raise ValueError(f'The installed pyreadstat cannot write {suffix}')
            meta = frame.attrs.get('scientific_metadata', {})
            formats = {name: value for name, value in meta.get('original_variable_types', {}).items()
                       if value and frame.attrs.get('scientific_format') == suffix}
            options = {'column_labels': meta.get('column_names_to_labels') or None,
                       'variable_format': formats or None}
            if suffix in ('.sav', '.dta'):
                labels = {}
                for name, values in meta.get('variable_value_labels', {}).items():
                    if name not in frame:
                        continue
                    converter = float if pd.api.types.is_numeric_dtype(frame[name]) else str
                    labels[name] = {converter(code): text for code, text in values.items()}
                options['variable_value_labels'] = labels or None
            if suffix == '.sav':
                options['missing_ranges'] = meta.get('missing_ranges') or None
            if suffix in ('.dta', '.sas7bdat'):
                options['missing_user_values'] = meta.get('missing_user_values') or None
            writer(frame, str(file), **options)
        else:
            raise ValueError(f'Unsupported output format: {suffix}')

    write_private(path, write)
