# SPDX-License-Identifier: GPL-3.0-or-later
"""Adapters for separately installed CTGAN and TVAE."""
import inspect
from importlib.util import find_spec

import numpy as np
import pandas as pd

from operations import checkpoint
from .engines import EngineInfo, _decode, _put_missing, _restore
from .metadata import CATEGORICAL, prepared


class NeuralEngine:
    def __init__(self, name):
        self.info = EngineInfo(
            name, ('ctgan', 'torch'), ('cpu', 'cuda'),
            'Optional ctgan distribution, independently licensed. CTGAN may propose categorical conditions; bounded rejection enforces them. '
            'Missing patterns are sampled separately from values. Training cancellation waits for fit to return.',
            'The upstream RNG is seeded; PyTorch and accelerator kernels may vary.')

    def fit(self, frame, variables, seed, options):
        if options.keys() - {'epochs', 'batch_size', 'device', 'pac', 'missing_policy'}:
            raise ValueError('Unknown neural engine parameter')
        if find_spec('ctgan') is None:
            raise ValueError('Install a compatible optional ctgan environment to use CTGAN or TVAE')
        from ctgan import CTGAN, TVAE
        import torch

        device = options.get('device', 'cpu')
        if device not in ('cpu', 'cuda') or device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('Choose CPU or an available CUDA device')
        epochs, batch = options.get('epochs', 100), options.get('batch_size', 100)
        if type(epochs) is not int or type(batch) is not int or not 1 <= epochs <= 10000 or batch < 2:
            raise ValueError('epochs and batch_size must be positive integers (batch_size at least 2)')
        policy = options.get('missing_policy', 'joint')
        if policy not in ('joint', 'marginal', 'complete'):
            raise ValueError('Invalid missing_policy')
        is_gan = self.info.name == 'ctgan'
        constructor = CTGAN if is_gan else TVAE
        kwargs = {'epochs': epochs, 'batch_size': batch}
        if is_gan:
            pac = options.get('pac', 10)
            if type(pac) is not int or pac < 1 or batch % pac or batch % 2:
                raise ValueError('CTGAN batch_size must be even and divisible by pac')
            kwargs['pac'] = pac
        elif 'pac' in options:
            raise ValueError('pac is specific to CTGAN')
        device_name = 'enable_gpu' if 'enable_gpu' in inspect.signature(constructor).parameters else 'cuda'
        kwargs[device_name] = device == 'cuda'
        training, discrete, specs, masks = {}, [], {}, {}
        for variable in variables:
            checkpoint('synthetic-fit')
            name = variable.name
            values = prepared(frame, variable)
            masks[name] = values.isna().to_numpy()
            if variable.method != 'empirical' or variable.probabilities is not None or variable.precision is not None:
                raise ValueError(f'{name}: parametric marginals, probability and precision overrides require a CPU empirical motor')
            from .engines import _marginal
            spec, _, _ = _marginal(values, variable)
            if policy == 'complete' and not spec['values']:
                raise ValueError(f'{name}: no observed values for complete output')
            specs[name] = spec
            if len(spec['values']) <= 1:
                continue
            if variable.kind == 'datetime':
                discrete.append(name)
                training[name] = values.astype('string').fillna(str(values.mode().iloc[0])).to_numpy(dtype=object)
            elif variable.kind in CATEGORICAL:
                discrete.append(name)
                values = values.astype(object)
                training[name] = values.fillna(values.mode().iloc[0]).to_numpy()
            else:
                training[name] = values.astype(float).fillna(float(values.median())).to_numpy()
        observed_masks = np.column_stack(list(masks.values())) if masks else np.empty((len(frame), 0), dtype=bool)
        fitted = None
        if training:
            if len(frame) < 2:
                raise ValueError('Neural engines require at least two training records')
            fitted = constructor(**kwargs)
            fitted.set_random_state(int(seed) % 2**32)
            fitted.fit(pd.DataFrame(training), discrete_columns=discrete)
            checkpoint()
        patterns = np.unique(observed_masks, return_counts=True, axis=0) if policy == 'joint' else None
        return fitted, specs, patterns, policy

    def sample(self, model, rows, rng, *, condition=None):
        fitted, specs, patterns, policy = model
        decoded = {}
        if fitted is not None:
            fitted.set_random_state(int(rng.integers(0, 2**32)))
            name = condition.get('column') if condition else None
            value = condition.get('value') if condition else None
            spec = specs.get(name, {})
            if (self.info.name == 'ctgan' and spec.get('kind') in CATEGORICAL and
                    len(spec['values']) > 1 and value in spec['values']):
                values = fitted.sample(rows, condition_column=name, condition_value=value)
            else:
                values = fitted.sample(rows)
        if patterns is not None:
            masks, weights = patterns
            combined = masks[rng.choice(len(weights), rows, p=weights / weights.sum())]
        for index, (name, spec) in enumerate(specs.items()):
            checkpoint('synthetic-sample')
            if fitted is None or name not in values:
                series = _decode(rng.random(rows), spec)
            elif spec['kind'] == 'datetime':
                series = pd.to_datetime(values[name], format='mixed', utc=',' in spec['dtype']).astype(spec['dtype'])
            else:
                column = values[name]
                if spec['kind'] in ('continuous', 'discrete'):
                    if spec['kind'] == 'discrete':
                        column = column.round()
                    low, high = spec['bounds'] or [min(spec['values']), max(spec['values'])]
                    column = column.clip(low, high)
                series = _restore(column.to_numpy(), spec)
            if policy != 'complete':
                mask = combined[:, index] if policy == 'joint' else rng.random(rows) < spec['missing']
                series = _put_missing(series, mask)
            decoded[name] = series
        return pd.DataFrame(decoded, index=range(rows))
