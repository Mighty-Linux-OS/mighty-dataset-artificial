# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-contained, script-free local HTML reports and optional plots."""
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path


import numpy as np

from operations import checkpoint
from .io import json_text, write_config, write_private
from .quality import NUMERIC, _numbers


def _plots(original, synthetic, kinds, orders, subgroups):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return [], 'Install optional matplotlib to add charts.'
    cols = [name for name in original if name in synthetic and kinds.get(name) not in (None, 'identifier')]
    plots = []

    def add(figure, title):
        buffer = BytesIO()
        FigureCanvasAgg(figure).print_png(buffer)
        plots.append((title, b64encode(buffer.getvalue()).decode('ascii')))

    for name in cols[:12]:
        checkpoint('synthetic-report')
        a, b = original[name], synthetic[name]
        if kinds[name] in NUMERIC:
            x, y = [_numbers(series, kinds[name], orders.get(name)).dropna().to_numpy() for series in (a, b)]
            if not len(x) or not len(y):
                continue
            figure = Figure(figsize=(10, 6), layout='constrained')
            hist, ecdf, box, density = figure.subplots(2, 2).flat
            bins = np.histogram_bin_edges(np.concatenate([x, y]), bins=20)
            for array, label in ((x, 'Reference'), (y, 'Synthetic')):
                hist.hist(array, bins=bins, density=True, alpha=.45, label=label)
                z = np.sort(array)
                ecdf.step(z, np.arange(1, len(z) + 1) / len(z), where='post', label=label)
                if len(array) > 1 and np.ptp(array) > 0:
                    from scipy.stats import gaussian_kde
                    grid = np.linspace(bins[0], bins[-1], 128)
                    try:
                        density.plot(grid, gaussian_kde(array[:10000])(grid), label=label)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
            hist.set_title('Histogram')
            hist.legend()
            ecdf.set_title('Empirical CDF')
            box.boxplot([x, y])
            box.set_xticks([1, 2], ['Reference', 'Synthetic'])
            box.set_title('Box plot')
            density.set_title('Kernel density')
        else:
            a, b = a.value_counts(normalize=True), b.value_counts(normalize=True)
            labels = a.head(12).index.union(b.head(12).index, sort=False)
            if not len(labels):
                continue
            figure = Figure(figsize=(9, 4), layout='constrained')
            axis = figure.subplots()
            i = np.arange(len(labels))
            axis.bar(i - .2, a.reindex(labels, fill_value=0), .4, label='Reference')
            axis.bar(i + .2, b.reindex(labels, fill_value=0), .4, label='Synthetic')
            axis.set_xticks(i, [str(label)[:40] for label in labels], rotation=35, ha='right')
            axis.set_ylabel('Proportion')
            axis.legend()
        figure.suptitle(name)
        add(figure, name)
    if cols:
        figure = Figure(figsize=(10, 4), layout='constrained')
        axis = figure.subplots()
        i = np.arange(len(cols[:20]))
        axis.bar(i - .2, original[cols[:20]].isna().mean(), .4, label='Reference')
        axis.bar(i + .2, synthetic[cols[:20]].isna().mean(), .4, label='Synthetic')
        axis.set_xticks(i, cols[:20], rotation=45, ha='right')
        axis.set_ylabel('Missing proportion')
        axis.legend()
        add(figure, 'Missing values')
    numeric = [name for name in cols if kinds[name] in NUMERIC][:12]
    if len(numeric) >= 2:
        figure = Figure(figsize=(10, 5), layout='constrained')
        for axis, table, label in zip(figure.subplots(1, 2), (original, synthetic), ('Reference', 'Synthetic')):
            encoded = table[numeric].apply(lambda series: _numbers(series, kinds[series.name], orders.get(series.name)))
            grid = axis.imshow(encoded.corr(method='spearman'), cmap='coolwarm', vmin=-1, vmax=1)
            axis.set_xticks(range(len(numeric)), numeric, rotation=60, ha='right')
            axis.set_yticks(range(len(numeric)), numeric)
            axis.set_title(label)
        figure.colorbar(grid, ax=figure.axes, shrink=.75)
        add(figure, 'Spearman correlations')
        x, y = numeric[:2]
        figure = Figure(figsize=(8, 5), layout='constrained')
        axis = figure.subplots()
        for table, label in ((original, 'Reference'), (synthetic, 'Synthetic')):
            selected = table[[x, y]].dropna()
            selected = selected.sample(min(len(selected), 1000), random_state=42)
            axis.scatter(_numbers(selected[x], kinds[x]), _numbers(selected[y], kinds[y]), s=6, alpha=.4, label=label)
        axis.set(xlabel=x, ylabel=y)
        axis.legend()
        add(figure, f'{x} and {y}')
    if subgroups:
        from .rules import predicate
        from matplotlib.patches import Patch
        groups = list(subgroups.items())[:12]
        fig = Figure(figsize=(10, 4), layout='constrained')
        ax = fig.subplots()
        locations = np.arange(len(groups))
        for offset, (table, name) in enumerate(((original, 'Reference'), (synthetic, 'Synthetic'))):
            rates = [predicate(table, rule).mean() for _, rule in groups]
            ax.bar(locations + (offset - .5) * .4, rates, .4, label=name)
        ax.set_xticks(locations, [name for name, _ in groups], rotation=40, ha='right')
        ax.set_ylabel('Subgroup proportion')
        ax.legend()
        add(fig, 'Subgroup proportions')
        if numeric:
            column = numeric[0]
            fig = Figure(figsize=(10, 4), layout='constrained')
            ax = fig.subplots()
            colors = ('#6287c2', '#d98754')
            for offset, table in enumerate((original, synthetic)):
                for index, (_, rule) in enumerate(groups):
                    values = _numbers(table.loc[predicate(table, rule), column], kinds[column],
                                      orders.get(column)).dropna()
                    if not values.empty:
                        ax.boxplot(values, positions=[index + (offset - .5) * .32], widths=.28,
                                   patch_artist=True, boxprops={'facecolor': colors[offset]})
            ax.set_xticks(locations, [name for name, _ in groups], rotation=40, ha='right')
            ax.set_ylabel(column)
            ax.legend(handles=[Patch(color=color, label=label) for color, label in
                               zip(colors, ('Reference', 'Synthetic'))])
            add(fig, f'{column} by subgroup')
    return plots, None


def write_report(report, path, *, original=None, synthetic=None, config=None):
    path = Path(path)
    if path.suffix.lower() == '.json':
        write_config(path, report)
        return
    if path.suffix.lower() != '.html':
        raise ValueError('Use .json or .html for the report')
    charts, message = [], None
    if original is not None and synthetic is not None:
        from .core import _partition, _selected_reference
        settings = config or report.get('configuration', {})
        if report.get('quality', {}).get('reference_kind') == 'training-partition':
            original, _ = _partition(original, settings, report['seed'])
        reference, kinds, orders = _selected_reference(original, settings)
        charts, message = _plots(reference, synthetic, kinds, orders, settings.get('subgroups'))
    images = ''.join(f'<figure><img alt="{escape(name, quote=True)}" src="data:image/png;base64,{data}">'
                     f'<figcaption>{escape(name)}</figcaption></figure>' for name, data in charts)
    metrics = escape(json_text(report))
    note = f'<p>{escape(message)}</p>' if message else ''
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            '<title>Mighty Synthetic Data — Report</title><style>'
            ':root{color-scheme:light dark}body{font:1rem system-ui;margin:2rem auto;padding:0 1rem;max-width:1050px}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere}figure{margin:1rem 0}img{max-width:100%;height:auto}'
            '</style><h1>Mighty Synthetic Data</h1><p>Local comparison report. Aggregate results and plots can contain '
            'sensitive information. Privacy metrics are empirical.</p>' + note + images
            + '<h2>Metrics and run configuration</h2><pre>' + metrics + '</pre></html>')
    checkpoint('synthetic-report')
    write_private(path, lambda temporary: temporary.write_text(page, encoding='utf-8'))
