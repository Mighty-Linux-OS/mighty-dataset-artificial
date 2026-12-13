# SPDX-License-Identifier: GPL-3.0-or-later
"""Scientific workflow inside the existing Mighty Synthetic Data window."""
import json
import math
from pathlib import Path


def attach_scientific(window, Gtk, tr):
    stack = window.dataset_stack
    pages = {}
    for key, title in (
        ('scientific-dataset', tr('Scientific dataset', 'Dataset científico')),
        ('metadata', tr('Metadata', 'Metadatos')),
        ('synthesizer', tr('Synthesizer', 'Sintetizador')),
        ('simulation', tr('Simulation', 'Simulación')),
        ('quality', tr('Quality & privacy', 'Calidad y privacidad')),
        ('scientific-export', tr('Scientific export', 'Exportación científica')),
    ):
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        stack.add_titled(page, key, title)
        pages[key] = page

    initial = window.controls
    source, result, report, report_source, errors = None, None, None, None, None
    metadata_rows = {}

    def label(text):
        widget = Gtk.Label(label=text, xalign=0, wrap=True)
        window.controls.append(widget)
        return widget

    def dropdown(title, choices):
        label(title)
        widget = Gtk.DropDown.new_from_strings(choices)
        widget.update_property([Gtk.AccessibleProperty.LABEL], [title])
        window.controls.append(widget)
        return widget

    def notify(en, es):
        window.status.set_text(tr(en, es))

    def details(data):
        from synthetic.io import json_text
        window.buffer.set_text(json_text(data) if not isinstance(data, str) else data)
        window.details.set_expanded(True)

    def settings():
        buffer = editor.get_buffer()
        data = json.loads(buffer.get_text(buffer.get_start_iter(), buffer.get_end_iter(), True))
        if not isinstance(data, dict):
            raise ValueError('Provide a JSON object in Metadata')
        return data

    def show_settings(data):
        from synthetic.io import json_text
        editor.get_buffer().set_text(json_text(data))
        rebuild_conditions(data)

    def rebuild_variables(profile):
        for widget in list(metadata_rows):
            columns.remove(widget)
        metadata_rows.clear()
        visible = [item['name'] for item in profile['columns'] if not (item['sensitive'] or item['excluded'])]
        rule_column.set_model(Gtk.StringList.new(visible))
        for item in profile['columns']:
            row = Gtk.ListBoxRow()
            tags = [item['kind'], item['dtype']]
            if item['sensitive']:
                tags.append(tr('sensitive', 'sensible'))
            if item['identifier_candidate']:
                tags.append(tr('possible ID', 'posible ID'))
            row.set_child(Gtk.Label(label=f"{item['name']}  ·  {' · '.join(tags)}", xalign=0, wrap=True))
            columns.append(row)
            metadata_rows[row] = item['name']

    def load(*_):
        path = dataset_path.get_text().strip()
        options = dict(encoding=encoding.get_text().strip() or None, separator=separator.get_text() or None,
                       decimal=decimal.get_text(), sheet=int(sheet.get_text()) if sheet.get_text().isdigit() else sheet.get_text(),
                       table=table.get_text() or None, dates=dates.get_text().split(), date_format=date_format.get_text() or None,
                       strings=strings.get_text().split())
        if not path:
            notify('Choose a dataset first.', 'Primero elegí un dataset.')
            return

        def operation():
            from synthetic import describe, read_table
            candidate = read_table(Path(path), **options)
            return candidate, describe(candidate)

        def done(output):
            nonlocal source
            source, profile = output
            rebuild_variables(profile)
            load_summary.set_text(tr(
                f"{profile['rows']} records · {len(profile['columns'])} variables · {profile['duplicates']} duplicates",
                f"{profile['rows']} registros · {len(profile['columns'])} variables · {profile['duplicates']} duplicados"))
            details(profile)

        window.worker(operation, done, show=False)

    def load_profile(*_):
        if source is None:
            notify('Load a dataset first.', 'Primero cargá un dataset.')
            return
        try:
            config = settings()
        except ValueError as error:
            details(str(error))
            return

        def operation():
            from synthetic import describe
            return describe(source, config)

        def done(profile):
            rebuild_variables(profile)
            details(profile)

        window.worker(operation, done, show=False)

    def edit_selected(*_):
        selected = [metadata_rows[row] for row in columns.get_selected_rows()]
        if not selected:
            notify('Select one or more variables.', 'Seleccioná una o más variables.')
            return
        try:
            data = settings()
            if not isinstance(data.get('columns', {}), dict):
                raise ValueError('Metadata columns must be an object')
            variables = data.setdefault('columns', {})
            kind = column_kind.get_selected()
            privacy = column_exclusion.get_selected()
            for name in selected:
                spec = variables.setdefault(name, {})
                if not isinstance(spec, dict):
                    raise ValueError(f'{name}: metadata must be an object')
                if kind:
                    spec['kind'] = kinds[kind - 1]
                if privacy == 1:
                    spec.update(exclude=True)
                elif privacy == 2:
                    spec.update(sensitive=True)
                elif privacy == 3:
                    spec.update(exclude=False, sensitive=False)
            show_settings(data)
        except ValueError as error:
            details(str(error))
            return
        notify('Variable metadata updated.', 'Metadatos de variables actualizados.')

    operators = ('eq', 'ne', 'gt', 'ge', 'lt', 'le', 'missing', 'present')
    operator_labels = ('=', '≠', '>', '≥', '<', '≤', tr('Missing', 'Ausente'), tr('Present', 'Presente'))

    def configuration_error(error):
        notify('Review the configuration.', 'Revisá la configuración.')
        details(str(error))

    def rebuild_conditions(config):
        while child := rule_list.get_first_child():
            rule_list.remove(child)
        for key, title in (('conditions', tr('Filter', 'Filtro')), ('quotas', tr('Quota', 'Cuota'))):
            entries = config.get(key, [])
            if not isinstance(entries, list):
                continue
            for index, rule in enumerate(entries):
                if not isinstance(rule, dict):
                    continue
                expression = rule.get('when', {}) if key == 'quotas' else rule
                if isinstance(expression, dict) and 'column' in expression and expression.get('op', 'eq') in operators:
                    operator = operator_labels[operators.index(expression.get('op', 'eq'))]
                    value = expression.get('other', expression.get('value', ''))
                    summary = f"{expression['column']} {operator} {value}".strip()
                else:
                    summary = tr('Compound condition', 'Condición compuesta')
                if key == 'quotas' and isinstance(rule.get('proportion'), (int, float)):
                    summary = f"{rule['proportion']:.1%} · {summary}"
                row = Gtk.Box(spacing=6)
                row.append(Gtk.Label(label=f'{title} · {summary}', xalign=0, hexpand=True, wrap=True))
                remove = Gtk.Button(icon_name='list-remove-symbolic', tooltip_text=tr('Remove rule', 'Quitar regla'))
                remove.update_property([Gtk.AccessibleProperty.LABEL], [
                    tr(f'Remove {summary}', f'Quitar {summary}')])
                remove.connect('clicked', remove_condition, key, rule, index)
                row.append(remove)
                rule_list.append(row)

    def remove_condition(button, key, rule, index):
        try:
            config = settings()
            entries = config.get(key, [])
            if index >= len(entries) or entries[index] != rule:
                rebuild_conditions(config)
                return
            entries.pop(index)
            if not entries:
                config.pop(key, None)
            show_settings(config)
        except (TypeError, ValueError) as error:
            configuration_error(error)

    def read_rule_value(text, series):
        from pandas.api import types

        if types.is_bool_dtype(series):
            values = {'true': True, 'false': False, 'verdadero': True, 'falso': False, '1': True, '0': False}
            if text.lower() not in values:
                raise ValueError(tr('Use true or false for a binary value.', 'Usá verdadero o falso.'))
            return values[text.lower()]
        if types.is_numeric_dtype(series):
            number = text.replace(',', '.')
            if types.is_integer_dtype(series) and number.lstrip('+-').isdigit():
                return int(number)
            value = float(number)
            if not math.isfinite(value):
                raise ValueError(tr('Enter a finite number.', 'Ingresá un número finito.'))
            return value
        return text

    def add_condition(quota):
        from synthetic.rules import predicate

        selected = rule_column.get_selected_item()
        if source is None or selected is None:
            notify('Load a dataset and select a variable.', 'Cargá un dataset y elegí una variable.')
            return
        try:
            config = settings()
            name = selected.get_string()
            operator = operators[rule_operator.get_selected()]
            condition = {'column': name, 'op': operator}
            if operator not in ('missing', 'present'):
                condition['value'] = read_rule_value(rule_value.get_text().strip(), source[name])
            predicate(source.head(1), condition)
            key = 'quotas' if quota else 'conditions'
            entries = config.setdefault(key, [])
            if not isinstance(entries, list):
                raise ValueError(tr('Rules must be stored as lists.', 'Las reglas deben estar en una lista.'))
            if quota:
                amount = rule_percent.get_value() / 100
                if amount + sum(float(rule['proportion']) for rule in entries) > 1 + 1e-12:
                    raise ValueError(tr('Quotas must add up to at most 100%.', 'Las cuotas pueden sumar hasta 100 %.'))
                entries.append({'proportion': amount, 'when': condition})
            else:
                entries.append(condition)
            show_settings(config)
            notify('Rule added.', 'Regla agregada.')
        except (KeyError, TypeError, ValueError) as error:
            configuration_error(error)

    def refresh_rules(expander, _):
        if expander.get_expanded():
            try:
                rebuild_conditions(settings())
            except (TypeError, ValueError) as error:
                configuration_error(error)

    def present_quality(data):
        while child := summary.get_first_child():
            summary.remove(child)
        quality, privacy, utility = (data.get(key, {}) for key in ('quality', 'privacy', 'utility'))

        def facts(title, values):
            values = [(name, value) for name, value in values if value is not None]
            if not values:
                return
            group = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE, css_classes=['boxed-list'])
            summary.append(Gtk.Label(label=title, xalign=0, css_classes=['heading']))
            for name, value in values:
                row = Gtk.Box(spacing=10, margin_top=6, margin_bottom=6, margin_start=8, margin_end=8)
                row.append(Gtk.Label(label=name, xalign=0, wrap=True, hexpand=True))
                row.append(Gtk.Label(label=str(value), xalign=1, selectable=True, wrap=True))
                group.append(row)
            summary.append(group)

        def display(value, percent=False):
            if value is None:
                return None
            return format(value, '.1%' if percent else '.3g')

        facts(tr('Fidelity', 'Fidelidad'), [
            (tr('Reference records', 'Registros de referencia'), quality.get('reference_rows')),
            (tr('Distance between missing-value patterns (TV)', 'Distancia entre patrones de faltantes (TV)'),
             display(quality.get('missing_pattern_total_variation'))),
            (tr('Rules with violations', 'Reglas con incumplimientos'), sum(
                bool(rule['output_violations']) for rule in data['constraints']) if 'constraints' in data else None),
        ])
        patterns = data.get('missingness', {})
        selected_groups = patterns.get('group_columns', [])
        if selected_groups:
            facts(tr('Missing-value patterns', 'Patrones de faltantes'), [
                (tr('Grouping variables', 'Variables de agrupación'), ', '.join(selected_groups)),
                (tr('Groups estimated', 'Grupos estimados'), patterns.get('estimated_groups')),
                (tr('Reference rows using global fallback', 'Registros de referencia con patrón global'),
                 patterns.get('fallback_reference_rows')),
            ])
            by_group = []
            for group in quality.get('missingness_by_group', {}).get('groups', []):
                key = ' / '.join(str(value) for value in group['key'])
                for item in group['rates']:
                    a, b = (display(item[table], percent=True) or '—' for table in ('reference', 'synthetic'))
                    difference = item['absolute_difference']
                    severity = -1 if difference is None else difference
                    by_group.append((severity, f"{key} · {item['name']}", f'{a} → {b}'))
            by_group.sort(key=lambda entry: entry[0], reverse=True)
            title = tr('Missing by group (reference → synthetic)', 'Faltantes por grupo (referencia → sintético)')
            if len(by_group) > 12:
                title = tr('Largest group differences (reference → synthetic)',
                           'Mayores diferencias por grupo (referencia → sintético)')
            facts(title, [(name, values) for _, name, values in by_group[:12]])
        facts(tr('Empirical disclosure risk', 'Riesgo empírico de divulgación'), [
            (tr('Exact matches', 'Coincidencias exactas'), display(privacy.get('exact_match_rate'), percent=True)),
            (tr('Median nearest-record distance (DCR)', 'Mediana de distancia al registro más cercano (DCR)'),
             display(privacy.get('dcr', {}).get('median'))),
        ])
        facts(tr('Held-out predictive utility', 'Utilidad predictiva con datos reservados'), [
            (f'{model} · {label}', display(utility.get(model, {}).get(key), percent))
            for model in ('TSTR', 'TRTR')
            for key, label, percent in [('accuracy', tr('accuracy', 'exactitud'), True), ('rmse', 'RMSE', False)]
        ])
        variables = []
        for item in quality.get('univariate', []):
            metric, key = ('KS', 'ks_statistic') if 'ks_statistic' in item else ('TV', 'total_variation')
            values = [f"{tr('Missing', 'Faltantes')} {item['reference_missing']:.1%} → {item['synthetic_missing']:.1%}"]
            if key in item:
                values.append(f'{metric} {display(item[key])}')
            variables.append((item['name'], ' · '.join(values)))
        facts(tr('Comparison by variable', 'Comparación por variable'), variables)

    def config_action(save):
        action = Gtk.FileChooserAction.SAVE if save else Gtk.FileChooserAction.OPEN
        dialog = Gtk.FileChooserNative.new(tr('Metadata file', 'Archivo de metadatos'), window, action,
                                           tr('Select', 'Elegir'), tr('Cancel', 'Cancelar'))

        def response(chooser, code):
            if code == Gtk.ResponseType.ACCEPT and chooser.get_file():
                path = chooser.get_file().get_path()
                if path:
                    from synthetic import read_config, write_config
                    try:
                        if save:
                            data = settings()
                            window.worker(lambda: write_config(Path(path), data), show=False)
                        else:
                            window.worker(lambda: read_config(Path(path)), show_settings, show=False)
                    except ValueError as error:
                        details(str(error))
            chooser.destroy()

        dialog.connect('response', response)
        dialog.show()

    def run(mode):
        try:
            config = settings()
            size = int(rows.get_text()) if rows.get_text() else None
            random_seed = int(seed.get_text())
        except ValueError as error:
            details(str(error))
            return
        engine = engine_names[engine_choice.get_selected()]
        current = source
        if mode in ('fidelity', 'benchmark', 'errors') and current is None:
            notify('Load a dataset first.', 'Primero cargá un dataset.')
            return
        if mode == 'fidelity':
            options = config.get('engine_options', {})
            if not isinstance(options, dict):
                configuration_error(tr('Engine settings must be an object.', 'Las opciones del motor deben estar en un objeto.'))
                return
            options = dict(options)
            if device_choice.get_sensitive() and device_choice.get_selected():
                options['device'] = 'cuda'
            if missingness_expander.get_sensitive():
                choice = missing_policy.get_selected()
                if choice:
                    policy = ('conditional', 'joint', 'complete')[choice - 1]
                    options['missing_policy'] = policy
                    if policy == 'conditional':
                        grouping = [name.strip() for name in group_fields.get_text().split(',') if name.strip()]
                        if grouping:
                            options['missing_by'] = grouping
                    else:
                        options.pop('missing_by', None)
                        options.pop('missing_group_min_rows', None)
            if options:
                config = config | {'engine_options': options}
        fitted_path = saved_model.get_text().strip()
        if mode == 'sample' and not fitted_path:
            notify('Select a fitted model first.', 'Primero elegí un modelo ajustado.')
            return
        dictionary = dictionary_path.get_text().strip()
        if mode == 'redcap' and not dictionary:
            notify('Choose a REDCap Data Dictionary CSV.', 'Elegí un diccionario de datos REDCap en CSV.')
            return
        event, instrument, instance = event_input.get_text(), instrument_input.get_text(), instance_input.get_text()

        def operation():
            from synthetic import from_schema, generate, inject_errors, load_model, sample
            from synthetic.benchmark import benchmark, monte_carlo
            from synthetic.redcap import format_records, read_dictionary
            if mode == 'fidelity':
                output = generate(current, size, engine=engine, config=config, seed=random_seed)
                return output, output.report, current, None
            if mode == 'sample':
                output = sample(load_model(fitted_path), 1000 if size is None else size, seed=random_seed)
                return output, output.report, None, None
            if mode == 'scratch':
                output = from_schema(config, size, seed=random_seed)
                return output, output.report, None, None
            if mode == 'benchmark':
                selection = tuple(config.get('benchmark_models', ('gaussian-copula', 'independent')))
                metrics = benchmark(current, size, models=selection, seeds=range(random_seed, random_seed + 3),
                                    config=config, priorities=config.get('priorities', ()))
                return None, metrics, None, None
            if mode == 'monte-carlo':
                reference = None if schema_simulation else current
                metrics = monte_carlo(config, original=reference, rows=size,
                                      engine=engine, seeds=range(random_seed, random_seed + 3))
                return None, metrics, None, None
            if mode == 'redcap':
                schema = read_dictionary(dictionary)
                output = from_schema(schema, size, seed=random_seed)
                output.frame = format_records(output.frame, schema, event=event or None,
                                              instrument=instrument or None, repeat_instance=int(instance) if instance else None)
                return output, output.report, None, None
            if not config.get('errors'):
                raise ValueError('Add an errors array to the metadata configuration')
            frame, ledger = inject_errors(current, config['errors'], random_seed)
            from synthetic import Result
            diagnostics = {'mode': 'data-quality-testing', 'seed': random_seed, 'rows': len(frame),
                           'recorded_errors': len(ledger), 'configuration': config}
            return Result(frame, diagnostics), diagnostics, None, ledger

        schema_simulation = run_from_schema.get_active()

        def done(output):
            nonlocal result, report, report_source, errors
            result, report, report_source, errors = output
            ready.set_text(tr(f'{len(result.frame)} synthetic records available' if result else 'Comparison ready',
                             f'{len(result.frame)} registros sintéticos disponibles' if result else 'Comparación lista'))
            present_quality(report)
            stack.set_visible_child_name('quality')
            window.details.set_expanded(False)

        window.worker(operation, done, show=False)

    def export(kind):
        paths = {'dataset': result_path, 'report': report_path, 'model': model_path, 'ledger': ledger_path}
        value = paths[kind].get_text().strip()
        if not value:
            notify('Choose a new file. Include its extension.', 'Elegí un archivo nuevo. Incluí la extensión.')
            return
        if ((kind == 'dataset' and result is None) or (kind == 'report' and report is None)
                or (kind == 'model' and (result is None or result.model is None)) or
                (kind == 'ledger' and errors is None)):
            notify('Run the corresponding workflow first.', 'Primero ejecutá la operación correspondiente.')
            return
        path = Path(value)

        def operation():
            from synthetic import save_model, write_config, write_table
            from synthetic.reports import write_report
            if kind == 'dataset':
                write_table(result.frame, path)
            elif kind == 'model':
                save_model(result.model, path)
            elif kind == 'ledger':
                write_config(path, {'seed': report['seed'], 'row_numbering': 'zero-based', 'errors': errors})
            else:
                write_report(report, path, original=report_source, synthetic=result.frame if result else None,
                             config=report.get('configuration'))

        window.worker(operation, lambda _: notify('Saved.', 'Guardado.'), show=False)

    def preview(reference=False):
        table = source if reference else result.frame if result else None
        if table is None:
            notify('Run the corresponding workflow first.', 'Primero ejecutá la operación correspondiente.')
            return
        if reference:
            try:
                from synthetic.core import _selected_reference
                table, _, _ = _selected_reference(table.head(8), settings())
            except (ValueError, KeyError, TypeError) as error:
                details(str(error))
                return
        details(table.head(8).to_string(index=False, max_cols=16, max_colwidth=30))

    window.controls = pages['scientific-dataset']
    dataset_path = window.entry(tr('Local dataset file', 'Archivo local de datos'))
    window.button(tr('Choose dataset…', 'Elegir dataset…'), lambda *_: window.chooser(dataset_path))
    options = Gtk.Expander(label=tr('Import options', 'Opciones de importación'))
    window.controls.append(options)
    import_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    options.set_child(import_options)
    window.controls = import_options
    encoding = window.entry(tr('File encoding', 'Codificación'))
    separator = window.entry(tr('CSV/TSV separator', 'Separador CSV/TSV'))
    decimal = window.entry(tr('Decimal separator', 'Separador decimal'), '.')
    sheet = window.entry(tr('Excel sheet name or number', 'Nombre o número de hoja Excel'), '0')
    table = window.entry(tr('SQLite table', 'Tabla SQLite'))
    dates = window.entry(tr('Date columns (space separated)', 'Columnas de fecha (separadas por espacios)'))
    date_format = window.entry(tr('Date format', 'Formato de fecha'))
    strings = window.entry(tr('Text columns (space separated)', 'Columnas de texto (separadas por espacios)'))
    window.controls = pages['scientific-dataset']
    window.button(tr('Load and profile', 'Cargar y perfilar'), load).add_css_class('suggested-action')
    load_summary = label('')
    window.button(tr('Preview selected reference fields', 'Previsualizar campos de referencia seleccionados'),
                  lambda *_: preview(reference=True))

    window.controls = pages['metadata']
    label(tr('Select variables to edit in a batch.', 'Seleccioná las variables para editar en conjunto.'))
    columns = Gtk.ListBox(selection_mode=Gtk.SelectionMode.MULTIPLE)
    scroll = Gtk.ScrolledWindow(min_content_height=112, max_content_height=180, propagate_natural_height=True)
    scroll.set_child(columns)
    window.controls.append(scroll)
    kinds = ('continuous', 'discrete', 'ordinal', 'nominal', 'binary', 'datetime', 'identifier', 'empty')
    column_kind = dropdown(tr('Semantic type', 'Tipo semántico'), [
        tr('Keep existing type', 'Mantener el tipo actual'),
        tr('Continuous', 'Continua'), tr('Discrete', 'Discreta'), 'Ordinal', 'Nominal',
        tr('Binary', 'Binaria'), tr('Date or time', 'Fecha u hora'), tr('Identifier', 'Identificador'), tr('Empty', 'Vacía')])
    column_exclusion = dropdown(tr('Training treatment', 'Tratamiento durante el ajuste'), [
        tr('Keep existing treatment', 'Mantener tratamiento'), tr('Exclude', 'Excluir'),
        tr('Mark sensitive and exclude', 'Marcar sensible y excluir'), tr('Include', 'Incluir')])
    window.button(tr('Apply to selected variables', 'Aplicar a variables seleccionadas'), edit_selected)
    window.button(tr('Refresh profile with metadata', 'Actualizar perfil con metadatos'), load_profile)
    label(tr('JSON metadata and rules', 'Metadatos y reglas JSON'))
    editor = Gtk.TextView(monospace=True, wrap_mode=Gtk.WrapMode.WORD_CHAR)
    editor.update_property([Gtk.AccessibleProperty.LABEL], [tr('JSON metadata and rules', 'Metadatos y reglas JSON')])
    editor.get_buffer().set_text('{}')
    config_scroll = Gtk.ScrolledWindow(min_content_height=180, propagate_natural_height=False)
    config_scroll.set_child(editor)
    window.controls.append(config_scroll)
    window.button(tr('Open JSON or YAML…', 'Abrir JSON o YAML…'), lambda *_: config_action(False))
    window.button(tr('Save metadata as…', 'Guardar metadatos como…'), lambda *_: config_action(True))

    window.controls = pages['synthesizer']
    engine_names = ('gaussian-copula', 'independent', 'ctgan', 'tvae')
    engine_choice = dropdown(tr('Engine', 'Motor'), [
        tr('Gaussian copula', 'Cópula gaussiana'), tr('Independent sampling', 'Muestreo independiente'),
        tr('CTGAN (optional)', 'CTGAN (opcional)'), tr('TVAE (optional)', 'TVAE (opcional)')])
    device_choice = dropdown(tr('Hardware for optional neural engines', 'Hardware para motores neuronales opcionales'),
                             ['CPU', 'CUDA'])
    device_choice.set_sensitive(False)
    engine_choice.connect('notify::selected', lambda widget, _: device_choice.set_sensitive(
        engine_names[widget.get_selected()] in ('ctgan', 'tvae')))
    rows = window.entry(tr('Records to generate (blank = default)', 'Registros a generar (vacío = predeterminado)'))
    seed = window.entry(tr('Random seed', 'Semilla aleatoria'), '42')
    window.button(tr('Fit and generate', 'Ajustar y generar'), lambda *_: run('fidelity')).add_css_class('suggested-action')
    synthesis_page = window.controls
    rule_expander = Gtk.Expander(label=tr('Filters and quotas', 'Filtros y cuotas'))
    rule_expander.connect('notify::expanded', refresh_rules)
    synthesis_page.append(rule_expander)
    window.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    rule_expander.set_child(window.controls)
    label(tr('Variable', 'Variable'))
    rule_column = Gtk.DropDown(model=Gtk.StringList.new([]))
    rule_column.update_property([Gtk.AccessibleProperty.LABEL], [tr('Rule variable', 'Variable de la regla')])
    window.controls.append(rule_column)
    rule_operator = dropdown(tr('Comparison', 'Comparación'), operator_labels)
    rule_value = window.entry(tr('Comparison value', 'Valor de comparación'))
    rule_operator.connect('notify::selected', lambda widget, _: rule_value.set_sensitive(widget.get_selected() < 6))
    window.button(tr('Add filter', 'Agregar filtro'), lambda *_: add_condition(False))
    label(tr('Quota percentage', 'Porcentaje de la cuota'))
    rule_percent = Gtk.SpinButton.new_with_range(0, 100, .1)
    rule_percent.set_digits(1)
    rule_percent.set_value(30)
    rule_percent.update_property([Gtk.AccessibleProperty.LABEL], [tr('Quota percentage', 'Porcentaje de la cuota')])
    window.controls.append(rule_percent)
    window.button(tr('Add quota', 'Agregar cuota'), lambda *_: add_condition(True))
    rule_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    window.controls.append(rule_list)
    window.controls = synthesis_page

    missingness_expander = Gtk.Expander(label=tr('Missing values', 'Datos faltantes'))
    window.controls.append(missingness_expander)
    window.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    missingness_expander.set_child(window.controls)
    missing_policy = dropdown(tr('Pattern of missing values', 'Patrón de datos faltantes'), [
        tr('Engine or configuration default', 'Predeterminado del motor o configuración'),
        tr('Preserve joint patterns by group', 'Conservar patrones conjuntos por grupo'),
        tr('Preserve joint patterns globally', 'Conservar patrones conjuntos globales'),
        tr('Generate complete records', 'Generar registros completos'),
    ])
    group_fields = window.entry(tr('Group variables (comma separated, blank = automatic)',
                                   'Variables de grupo (separadas por coma, vacío = automático)'))
    group_fields.set_sensitive(False)
    missing_policy.connect('notify::selected',
                           lambda widget, _: group_fields.set_sensitive(widget.get_selected() == 1))
    engine_choice.connect('notify::selected', lambda widget, _: missingness_expander.set_sensitive(
        engine_names[widget.get_selected()] in ('gaussian-copula', 'independent')))
    window.controls = synthesis_page

    model_expander = Gtk.Expander(label=tr('Use a fitted model', 'Usar un modelo ajustado'))
    window.controls.append(model_expander)
    window.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    model_expander.set_child(window.controls)
    saved_model = window.entry(tr('Previously fitted empirical model (.json)', 'Modelo empírico ajustado (.json)'))
    window.button(tr('Choose model…', 'Elegir modelo…'), lambda *_: window.chooser(saved_model))
    window.button(tr('Generate from fitted model', 'Generar con el modelo ajustado'), lambda *_: run('sample'))

    window.controls = pages['simulation']
    window.button(tr('Generate from schema', 'Generar a partir de un esquema'), lambda *_: run('scratch'))
    run_from_schema = Gtk.CheckButton(label=tr('Run Monte Carlo from schema', 'Ejecutar Monte Carlo a partir de un esquema'))
    window.controls.append(run_from_schema)
    window.button(tr('Run Monte Carlo', 'Ejecutar Monte Carlo'), lambda *_: run('monte-carlo'))
    window.button(tr('Inject declared data errors', 'Introducir errores de datos declarados'), lambda *_: run('errors'))
    dictionary_path = window.entry(tr('REDCap Data Dictionary CSV', 'Diccionario de datos REDCap en CSV'))
    window.button(tr('Choose dictionary…', 'Elegir diccionario…'), lambda *_: window.chooser(dictionary_path))
    event_input = window.entry(tr('REDCap event name (optional)', 'Nombre de evento REDCap (opcional)'))
    instrument_input = window.entry(tr('Repeating instrument (optional)', 'Instrumento repetitivo (opcional)'))
    instance_input = window.entry(tr('Repeat instance', 'Número de repetición'))
    window.button(tr('Generate REDCap records', 'Generar registros REDCap'), lambda *_: run('redcap'))

    window.controls = pages['quality']
    ready = label('')
    window.button(tr('Preview generated records', 'Previsualizar registros generados'), lambda *_: preview())
    window.button(tr('Show latest report', 'Mostrar último informe'), lambda *_: details(report) if report else None)
    window.button(tr('Benchmark engines', 'Comparar motores'), lambda *_: run('benchmark'))
    summary = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    window.controls.append(summary)

    window.controls = pages['scientific-export']
    label(tr('Review plots, models and error ledgers before sharing. They can contain sensitive information.',
             'Revisá las gráficas, los modelos y los registros de errores antes de compartirlos. Pueden contener información sensible.'))
    targets = {}
    for key, title, action in (
        ('dataset', tr('Dataset output file', 'Archivo de salida del dataset'), tr('Save dataset', 'Guardar dataset')),
        ('report', tr('Report output file (.json or .html)', 'Archivo de informe (.json o .html)'), tr('Save report', 'Guardar informe')),
        ('model', tr('Empirical model file (.json)', 'Archivo de modelo empírico (.json)'), tr('Save model', 'Guardar modelo')),
        ('ledger', tr('Error ledger file (.json)', 'Registro de errores (.json)'), tr('Save error ledger', 'Guardar registro de errores')),
    ):
        target = window.entry(title)
        targets[key] = target
        window.button(tr('Choose destination…', 'Elegir destino…'), lambda _, target=target: window.chooser(target, save=True))
        window.button(action, lambda _, key=key: export(key))
    result_path, report_path, model_path, ledger_path = (targets[name] for name in ('dataset', 'report', 'model', 'ledger'))
    window.controls = initial
    stack.set_visible_child_name('scientific-dataset')
