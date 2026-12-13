# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducible engine comparisons and Monte Carlo runs."""
from collections import defaultdict
import copy
import os
from pathlib import Path
import threading

import numpy as np

from operations import checkpoint
from .core import engines, from_schema, generate
from .quality import numeric_summary


def _rss_bytes():
    try:
        resident = int(Path('/proc/self/statm').read_text().split()[1])
        return resident * os.sysconf('SC_PAGE_SIZE')
    except (OSError, IndexError, ValueError):
        return None


def _measure(action, device):
    start_memory = _rss_bytes()
    peak = [start_memory or 0]
    gpu_samples = []
    finished = threading.Event()

    def watch():
        while not finished.wait(.025):
            peak[0] = max(peak[0], _rss_bytes() or 0)
            if torch is not None:
                try:
                    gpu_samples.append(torch.cuda.utilization())
                except (ImportError, RuntimeError, OSError):
                    continue

    observer = threading.Thread(target=watch, daemon=True)
    torch = None
    if device == 'cuda':
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            else:
                torch = None
        except ImportError:
            torch = None
    observer.start()
    try:
        result = action()
    finally:
        finished.set()
        observer.join()
    peak[0] = max(peak[0], _rss_bytes() or 0)
    return result, {'rss_before_bytes': start_memory, 'rss_peak_sampled_bytes': peak[0] or None,
                    'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch else None,
                    'device_utilization_mean_percent': _average(gpu_samples)}


def _average(items):
    return float(np.mean(items)) if items else None


def _metrics(report):
    quality, risk = report['quality'], report['privacy']
    measurements = {
        'mean_ks': _average([item['ks_statistic'] for item in quality.get('univariate', []) if 'ks_statistic' in item]),
        'mean_categorical_tv': _average([item['total_variation'] for item in quality.get('univariate', [])
                                        if 'total_variation' in item]),
        'mean_joint_tv': _average([item['joint_total_variation'] for item in quality.get('pairs', [])
                                   if item['joint_total_variation'] is not None]),
        'mean_subgroup_ks': _average([item['ks_statistic'] for group in quality.get('subgroups', [])
                                      for item in group['quality'] if 'ks_statistic' in item]),
        'missing_pattern_tv': quality.get('missing_pattern_total_variation'),
        'exact_match_rate': risk.get('exact_match_rate'), 'median_dcr': risk.get('dcr', {}).get('median'),
        'median_nndr': risk.get('nndr', {}).get('median'),
        'output_violations': sum(item['output_violations'] for item in report['constraints']),
        'training_seconds': report['seconds']['training'], 'generation_seconds': report['seconds']['generation'],
    }
    utility = report.get('utility', {})
    for option in ('TSTR', 'TRTR'):
        for key in ('macro_f1', 'rmse'):
            if key in utility.get(option, {}):
                measurements[f'{option.lower()}_{key}'] = utility[option][key]
    return measurements


def benchmark(frame, rows=None, *, models=('gaussian-copula', 'independent'), seeds=(42, 43, 44),
              config=None, priorities=()) -> dict:
    config = config or {}
    names = {entry['name'] for entry in engines()}
    if (not models or len(set(models)) != len(models) or set(models) - names or
            not seeds or len(set(seeds)) != len(seeds)):
        raise ValueError('Select distinct known engines and seeds')
    summaries = defaultdict(lambda: defaultdict(list))
    runs = []
    base = {key: value for key, value in config.items() if key not in ('per_engine', 'engine_options')}
    for engine in models:
        options = config.get('per_engine', {}).get(engine, config.get('engine_options', {}))
        settings = base | {'engine_options': options}
        for seed in seeds:
            checkpoint('synthetic-benchmark')
            try:
                output, resources = _measure(
                    lambda: generate(frame, rows, engine=engine, config=settings, seed=seed), options.get('device'))
            except (ImportError, ValueError, RuntimeError) as error:
                from operations import Cancelled
                if isinstance(error, Cancelled):
                    raise
                runs.append({'engine': engine, 'seed': seed, 'error': str(error)})
                continue
            measures = _metrics(output.report)
            runs.append({'engine': engine, 'seed': seed, 'metrics': measures, 'resources': resources,
                         'report': output.report})
            for metric, number in measures.items():
                if number is not None:
                    summaries[engine][metric].append(number)
    known = {key for engine in summaries.values() for key in engine}
    # If an otherwise valid metric had no observations, it remains absent in the summary.
    if any(key not in known for key in priorities):
        raise ValueError('At least one priority metric was unavailable across all runs')
    statistics = {engine: {metric: numeric_summary(np.asarray(numbers, dtype=float))
                           for metric, numbers in scores.items()} for engine, scores in summaries.items()}
    return {'seeds': list(seeds), 'priorities': list(priorities), 'runs': runs, 'summary': statistics,
            'priority_metrics': {metric: {engine: scores[metric] for engine, scores in statistics.items()
                                          if metric in scores} for metric in priorities},
            'resource_notes': 'RSS sampled in the current process every 25 ms. CUDA records peak allocated memory '
                              'and, when NVML is available, device-wide utilization. Compare on the same hardware.'}


def monte_carlo(config, *, original=None, rows=None, engine='gaussian-copula', seeds=(42, 43, 44)):
    """Run declared scenario configurations, including a baseline when supplied."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Use distinct Monte Carlo seeds')
    scenarios = config.get('scenarios', {'baseline': {}})
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError('Provide named scenario configurations')
    base = {key: value for key, value in config.items() if key not in ('scenarios', 'summaries')}
    summaries = config.get('summaries', [])
    output = {}
    for name, changes in scenarios.items():
        values = defaultdict(list)
        reports = []
        settings = copy.deepcopy(base | changes)
        if isinstance(base.get('columns'), dict) and isinstance(changes.get('columns'), dict):
            settings['columns'] = copy.deepcopy(base['columns'])
            for column, overrides in changes['columns'].items():
                settings['columns'][column] = settings['columns'].get(column, {}) | overrides
        for seed in seeds:
            checkpoint('synthetic-simulation')
            run = from_schema(settings, rows, seed=seed) if original is None else generate(
                original, rows, engine=engine, config=settings, seed=seed)
            reports.append(run.report)
            for column in summaries:
                data = run.frame[column].dropna()
                if len(data):
                    values[column].append(float(data.astype(float).mean()))
        output[name] = {'runs': reports, 'column_means_between_seeds': {
            column: numeric_summary(np.asarray(numbers)) for column, numbers in values.items()}}
    return {'mode': 'monte-carlo', 'seeds': list(seeds), 'scenarios': output}
