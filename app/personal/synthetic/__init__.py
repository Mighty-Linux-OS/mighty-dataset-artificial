# SPDX-License-Identifier: GPL-3.0-or-later
"""Python entry points for Mighty Synthetic Data."""
from .core import (
    VERSION, Fitted, Result, describe, engines, fit, from_schema, generate, load_model,
    sample, save_model, validate,
)
from .io import read_config, read_table, write_config, write_table
from .simulation import inject_errors

__all__ = [
    'VERSION', 'Fitted', 'Result', 'describe', 'engines', 'fit', 'from_schema', 'generate',
    'inject_errors', 'load_model', 'read_config', 'read_table', 'sample', 'save_model',
    'validate', 'write_config', 'write_table',
]
