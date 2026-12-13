# SPDX-License-Identifier: GPL-3.0-or-later
"""Local REDCap dictionary translation with explicit unsupported fields."""
import csv
from datetime import date
import re

from operations import checkpoint

NAME = 'Variable / Field Name'
FIELD = re.compile(r'\[([A-Za-z][A-Za-z0-9_]*)(?:\(([0-9]+)\))?\]')
TOKEN = re.compile(r"""\s*(\[[A-Za-z][A-Za-z0-9_]*(?:\([0-9]+\))?\]|<=|>=|<>|!=|=|<|>|\(|\)|\band\b|\bor\b|'[^']*'|"[^"]*"|[-+]?\d+(?:\.\d+)?)""", re.I)


def _field(token):
    match = FIELD.fullmatch(token)
    if match is None:
        raise ValueError('Expected a REDCap field reference')
    name, checkbox = match.groups()
    return name if checkbox is None else f'{name}___{checkbox}'


def _literal(value):
    if value[:1] in ('"', "'"):
        value = value[1:-1]
    if re.fullmatch(r'-?(0|[1-9]\d*)', value):
        return int(value)
    if re.fullmatch(r'-?\d+\.\d+', value):
        return float(value)
    return value


def branching(text):
    """Translate comparisons combined with AND, OR and parentheses."""
    tokens = []
    while text.strip():
        match = TOKEN.match(text)
        if not match:
            raise ValueError('Unsupported branching token')
        tokens.append(match[1])
        text = text[match.end():]
    cursor = 0

    def take():
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError('Incomplete branching expression')
        token = tokens[cursor]
        cursor += 1
        return token

    def peek():
        return tokens[cursor].lower() if cursor < len(tokens) else ''

    def comparison():
        token = take()
        if token == '(':
            result = chain('or')
            if take() != ')':
                raise ValueError('Unbalanced branching parentheses')
            return result
        name, op, right = _field(token), take(), take()
        mapping = {'=': 'eq', '<>': 'ne', '!=': 'ne', '<': 'lt', '>': 'gt', '<=': 'le', '>=': 'ge'}
        if op not in mapping:
            raise ValueError('Unsupported branching comparison')
        if right in ("''", '""') and op in ('=', '<>', '!='):
            return {'column': name, 'op': 'missing' if op == '=' else 'present'}
        return {'column': name, 'op': mapping[op]} | (
            {'other': _field(right)} if FIELD.fullmatch(right) else {'value': _literal(right)})

    def chain(join):
        term = (lambda: chain('and')) if join == 'or' else comparison
        terms = [term()]
        while peek() == join:
            take()
            terms.append(term())
        if len(terms) == 1:
            return terms[0]
        return {'all' if join == 'and' else 'any': terms}

    result = chain('or')
    if cursor != len(tokens):
        raise ValueError('Unexpected trailing branching tokens')
    return result


def _calculation(text):
    reference = r'\[[A-Za-z][A-Za-z0-9_]*\]'
    binary = re.fullmatch(rf'\s*({reference}|[-+]?\d+(?:\.\d+)?)\s*([+*/^-])\s*({reference}|[-+]?\d+(?:\.\d+)?)\s*', text)
    aggregate = re.fullmatch(r'\s*(sum|mean|min|max)\s*\((.+)\)\s*', text, re.I)
    if binary:
        left, op, right = binary.groups()
        operation = {'+': 'add', '-': 'subtract', '*': 'multiply', '/': 'divide', '^': 'power'}[op]
        values = [left, right]
    elif aggregate:
        operation, args = aggregate.groups()
        values = [value.strip() for value in args.split(',')]
    else:
        raise ValueError('Unsupported calculation')
    args = [{'column': _field(value)} if FIELD.fullmatch(value) else _literal(value) for value in values]
    if not all(isinstance(value, (dict, int, float)) for value in args):
        raise ValueError('Unsupported calculation arguments')
    return {'op': operation.lower(), 'args': args}


def _options(text):
    options = {}
    for choice in text.split('|'):
        code, delimiter, label = choice.partition(',')
        if not delimiter or not code.strip():
            raise ValueError('Expected pipe-separated options in code, label format')
        value = _literal(code.strip())
        if value in options:
            raise ValueError('Duplicate option codes')
        options[value] = label.strip()
    return options


def _numeric(validation, lower, upper):
    integer = validation in ('integer', 'number_0dp')
    lo, hi = float(lower or 0), float(upper or 100)
    if lo > hi or integer and (lo % 1 or hi % 1):
        raise ValueError('Invalid REDCap numeric range')
    if lo == hi:
        return {'constant': int(lo) if integer else lo}
    if integer:
        return {'dtype': 'Int64', 'distribution': {'name': 'uniform',
                                                    'parameters': {'loc': lo - .5, 'scale': hi - lo + 1}}}
    return {'distribution': {'name': 'uniform', 'parameters': {'loc': lo, 'scale': hi - lo}}}


def read_dictionary(path, *, encoding='utf-8-sig') -> dict:
    """Return a reusable schema and a translation report from an exported CSV."""
    checkpoint('synthetic-import')
    with open(path, encoding=encoding, newline='') as stream:
        table = csv.DictReader(stream)
        if NAME not in (table.fieldnames or []):
            raise ValueError('Choose an exported REDCap Data Dictionary CSV')
        records = list(table)
    output = {'columns': {}, 'constraints': [],
              'redcap': {'instruments': {}, 'fields': {}, 'unsupported': [], 'record_id': None}}
    columns, information = output['columns'], output['redcap']
    for index, row in enumerate(records):
        checkpoint()
        name = row[NAME].strip()
        kind = row.get('Field Type', '').strip().lower()
        if kind == 'descriptive':
            continue
        if not re.fullmatch(r'[a-z][a-z0-9_]*', name, re.I) or name in information['fields']:
            raise ValueError(f'Invalid or repeated REDCap variable: {name}')
        validation = row.get('Text Validation Type OR Show Slider Number', '').strip().lower()
        lower = row.get('Text Validation Min', '').strip()
        upper = row.get('Text Validation Max', '').strip()
        choices = row.get('Choices, Calculations, OR Slider Labels', '').strip()
        instrument = row.get('Form Name', '').strip()
        required = row.get('Required Field?', '').strip().lower() == 'y'
        identifier = row.get('Identifier?', '').strip().lower() == 'y'
        info = {'instrument': instrument, 'field_type': kind, 'validation': validation,
                'label': row.get('Field Label', ''), 'required': required, 'identifier': identifier,
                'branching': row.get('Branching Logic (Show field only if...)', '').strip(),
                'lower': lower, 'upper': upper}
        information['fields'][name] = info
        information['instruments'].setdefault(instrument, []).append(name)
        names = [name]
        try:
            if index == 0:
                information['record_id'] = name
                columns[name] = {'kind': 'identifier'}
            elif identifier:
                columns[name] = {'constant': ''}
                information['unsupported'].append({'field': name, 'reason': 'Personal identifier left blank'})
            elif kind in ('radio', 'dropdown', 'checkbox'):
                options = _options(choices)
                info['options'] = [{'code': key, 'label': value} for key, value in options.items()]
                if kind == 'checkbox':
                    names = [f'{name}___{code}' for code in options]
                    columns.update({key: {'categories': [0, 1], 'probabilities': [.75, .25]} for key in names})
                else:
                    columns[name] = {'categories': list(options)}
            elif kind in ('yesno', 'truefalse'):
                columns[name] = {'categories': [0, 1]}
            elif kind == 'calc':
                columns[name] = {'derived': _calculation(choices)}
            elif validation.startswith('date_') and not validation.startswith('datetime'):
                dates = [date.fromisoformat(value).isoformat() for value in
                         (lower or min(upper or '2000-01-01', '2000-01-01'),
                          upper or max(lower or '2025-01-01', '2025-01-01'))]
                columns[name] = {'date_range': dates, 'dtype': 'datetime64[ns]'}
            elif validation.startswith(('number', 'integer')) or kind == 'slider':
                columns[name] = _numeric(validation, lower, upper)
            else:
                columns[name] = {'constant': ''}
                if kind not in ('text', 'notes'):
                    information['unsupported'].append({'field': name, 'reason': f'Unsupported field type {kind}'})
            if info['branching']:
                condition = branching(info['branching'])
                for key in names:
                    if 'derived' not in columns[key]:
                        columns[key]['missing'] = {'mechanism': 'mar', 'rate': 1, 'when': {'not': condition}}
                info['condition'] = condition
            if required and not identifier:
                for key in names:
                    rule = {'type': 'required', 'column': key, 'action': 'warn', 'name': key + ' required'}
                    if info.get('condition'):
                        rule['when'] = info['condition']
                    output['constraints'].append(rule)
        except ValueError as error:
            information['unsupported'].append({'field': name, 'reason': str(error)})
            for key in names:
                columns.setdefault(key, {'constant': ''})
    if not columns or information['record_id'] is None:
        raise ValueError('The dictionary must start with the REDCap record identifier')
    from .rules import condition_columns
    for name, info in information['fields'].items():
        condition = info.get('condition')
        if condition:
            dependencies = condition_columns(condition)
            affected = [key for key in columns if key == name or key.startswith(name + '___')]
            if not dependencies <= columns.keys() or set(affected) & dependencies:
                for key in affected:
                    columns[key].pop('missing', None)
                info.pop('condition')
                output['constraints'] = [rule for rule in output['constraints'] if rule['column'] not in affected]
                information['unsupported'].append({'field': name, 'reason': 'Branching has unknown or self references'})
    return output


def format_records(frame, schema, *, event=None, instrument=None, repeat_instance=None):
    """Prepend optional locally supplied event and repeating-instrument values."""
    frame = frame.copy()
    from .rules import predicate
    for name, field in schema.get('redcap', {}).get('fields', {}).items():
        if name in frame and field.get('condition') and schema['columns'][name].get('derived'):
            frame[name] = frame[name].where(predicate(frame, field['condition']))
    record_id = schema.get('redcap', {}).get('record_id')
    if instrument and (repeat_instance is None or repeat_instance < 1):
        raise ValueError('A repeating instrument needs a positive instance number')
    if instrument and instrument not in schema.get('redcap', {}).get('instruments', {}):
        raise ValueError('Unknown REDCap instrument')
    offset = 1 if record_id in frame else 0
    for name, value in [('redcap_event_name', event), ('redcap_repeat_instrument', instrument),
                        ('redcap_repeat_instance', repeat_instance)]:
        if value is not None:
            frame.insert(offset, name, value)
            offset += 1
    return frame
