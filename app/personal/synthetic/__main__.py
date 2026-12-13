# SPDX-License-Identifier: GPL-3.0-or-later
"""Local command-line interface for the existing Mighty Synthetic Data app."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from operations import checkpoint, publish

from .benchmark import benchmark, monte_carlo
from .core import VERSION, describe, engines, from_schema, generate, load_model, sample, save_model, validate
from .io import json_text, read_config, read_table, write_config, write_table
from .redcap import format_records, read_dictionary
from .reports import write_report
from .simulation import inject_errors


def _input(parser, required=True):
    parser.add_argument('--input', type=Path, required=required)
    parser.add_argument('--encoding')
    parser.add_argument('--separator')
    parser.add_argument('--decimal', default='.')
    parser.add_argument('--sheet', default='0')
    parser.add_argument('--table')
    parser.add_argument('--dates', nargs='+', default=[])
    parser.add_argument('--date-format')
    parser.add_argument('--strings', nargs='+', default=[])


def _config(parser):
    parser.add_argument('--config', type=Path, help='JSON or YAML configuration')


def _output(parser, *, required=True):
    parser.add_argument('--output', type=Path, required=required)


def _run(parser, *, model=True):
    parser.add_argument('--rows', type=int)
    parser.add_argument('--seed', type=int)
    if model:
        parser.add_argument('--model', default='gaussian-copula')


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version='Mighty Synthetic Data ' + VERSION)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('engines', help='List engines, hardware and availability')
    profile = commands.add_parser('profile', help='Profile a local dataset')
    _input(profile)
    _config(profile)
    _output(profile, required=False)
    generation = commands.add_parser('generate', help='Fit and generate from an original table')
    _input(generation)
    _config(generation)
    _output(generation)
    _run(generation)
    generation.add_argument('--report', type=Path)
    generation.add_argument('--save-model', type=Path)
    generation.add_argument('--skip-evaluation', action='store_true')
    scratch = commands.add_parser('generate-from-schema', help='Generate from JSON or YAML without a source')
    _output(scratch)
    _run(scratch, model=False)
    scratch.add_argument('--schema', type=Path, required=True)
    scratch.add_argument('--report', type=Path)
    sampling = commands.add_parser('sample', help='Generate from a previously saved empirical model')
    _output(sampling)
    _run(sampling, model=False)
    _config(sampling)
    sampling.add_argument('--fitted', type=Path, required=True)
    sampling.add_argument('--report', type=Path)
    validation = commands.add_parser('validate', help='Compare original and synthetic data')
    _input(validation)
    _config(validation)
    _output(validation, required=False)
    validation.add_argument('--synthetic', type=Path, required=True)
    validation.add_argument('--synthetic-table')
    validation.add_argument('--seed', type=int, default=42)
    benchmarks = commands.add_parser('benchmark', help='Compare engines across matched seeds')
    _input(benchmarks)
    _config(benchmarks)
    _output(benchmarks, required=False)
    benchmarks.add_argument('--rows', type=int)
    benchmarks.add_argument('--models', nargs='+', default=['gaussian-copula', 'independent'])
    benchmarks.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    benchmarks.add_argument('--prioritize', nargs='+', default=[])
    sim = commands.add_parser('simulate', help='Run named scenarios across Monte Carlo seeds')
    _input(sim, required=False)
    _config(sim)
    _output(sim, required=False)
    sim.add_argument('--rows', type=int)
    sim.add_argument('--model', default='gaussian-copula')
    sim.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    errors = commands.add_parser('inject-errors', help='Corrupt a test dataset and export an independent error ledger')
    _input(errors)
    _config(errors)
    _output(errors)
    errors.add_argument('--ledger', type=Path, required=True)
    errors.add_argument('--seed', type=int, default=42)
    redcap = commands.add_parser('redcap', help='Translate a local REDCap Data Dictionary')
    redcap.add_argument('--dictionary', type=Path, required=True)
    redcap.add_argument('--encoding', default='utf-8-sig')
    redcap.add_argument('--config-output', type=Path)
    redcap.add_argument('--rows', type=int, default=100)
    redcap.add_argument('--seed', type=int, default=42)
    redcap.add_argument('--event')
    redcap.add_argument('--instrument')
    redcap.add_argument('--repeat-instance', type=int)
    _output(redcap, required=False)
    return parser


def _read(args):
    return read_table(args.input, encoding=args.encoding, separator=args.separator,
                      decimal=args.decimal, sheet=int(args.sheet) if args.sheet.isdigit() else args.sheet,
                      table=args.table, dates=args.dates, date_format=args.date_format, strings=args.strings)


def _report(report, path=None, **settings):
    if path is None:
        print(json_text(report), end='')
    else:
        write_report(report, path, **settings)


def _preflight(args):
    paths = [getattr(args, key, None) for key in ('output', 'report', 'save_model', 'ledger', 'config_output')]
    outputs = [path for path in paths if path is not None]
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError('Give each output a different file path')
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Output already exists: {path}')
        if not path.parent.is_dir():
            raise ValueError(f'Output directory does not exist: {path.parent}')
    reports = [getattr(args, key, None) for key in ('report',)]
    if args.command in ('profile', 'validate', 'benchmark', 'simulate'):
        reports.append(args.output)
    if any(path and path.suffix.lower() not in ('.json', '.html') for path in reports):
        raise ValueError('Reports use .json or .html')
    if getattr(args, 'save_model', None) and args.model not in ('gaussian-copula', 'independent'):
        raise ValueError('Safe model export is available for the empirical engines')



def _deliver(artifacts):
    """Render all outputs before publishing any, keeping staging on each target filesystem."""
    with ExitStack() as staging:
        ready = []
        for destination, writer in artifacts:
            directory = staging.enter_context(TemporaryDirectory(prefix='.mighty-run-', dir=destination.parent))
            temporary = Path(directory) / destination.name
            writer(temporary)
            ready.append((temporary, destination))
        checkpoint()
        for temporary, destination in ready:
            publish(temporary, destination)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _preflight(args)
        config_path = getattr(args, 'config', None)
        config = read_config(config_path) if config_path else {}
        seed = getattr(args, 'seed', None)
        if seed is None:
            seed = 42
        command = args.command
        if command == 'engines':
            _report({'engines': engines()})
            return 0
        if command == 'redcap':
            schema = read_dictionary(args.dictionary, encoding=args.encoding)
            if args.output:
                run = from_schema(schema, args.rows, seed=seed)
                records = format_records(run.frame, schema, event=args.event, instrument=args.instrument,
                                         repeat_instance=args.repeat_instance)
                write_table(records, args.output)
            if args.config_output:
                write_config(args.config_output, schema)
            if not args.output and not args.config_output:
                _report(schema)
            return 0
        original = _read(args) if getattr(args, 'input', None) else None
        if command == 'profile':
            _report(describe(original, config), args.output)
        elif command == 'validate':
            synthetic = read_table(args.synthetic, dates=args.dates, date_format=args.date_format,
                                   strings=args.strings, table=args.synthetic_table)
            _report(validate(original, synthetic, config=config, seed=seed), args.output,
                    original=original, synthetic=synthetic, config=config)
        elif command == 'benchmark':
            _report(benchmark(original, args.rows, models=args.models, seeds=args.seeds,
                              config=config, priorities=args.prioritize), args.output)
        elif command == 'simulate':
            _report(monte_carlo(config, original=original, rows=args.rows,
                               engine=args.model, seeds=args.seeds), args.output)
        elif command == 'inject-errors':
            if 'errors' not in config:
                raise ValueError('Choose a configuration containing an errors array')
            frame, ledger = inject_errors(original, config['errors'], seed)
            metadata = {'seed': seed, 'row_numbering': 'zero-based', 'errors': ledger}
            _deliver([(args.ledger, lambda path: write_config(path, metadata)),
                      (args.output, lambda path: write_table(frame, path))])
        else:
            if command == 'generate':
                result = generate(original, args.rows, engine=args.model, config=config,
                                  seed=seed, evaluate=not args.skip_evaluation)
            elif command == 'sample':
                model = load_model(args.fitted)
                result = sample(model, 1000 if args.rows is None else args.rows, seed=args.seed, config=config)
            else:
                result = from_schema(read_config(args.schema), args.rows, seed=seed)
            artifacts = [(args.output, lambda path: write_table(result.frame, path))]
            if getattr(args, 'save_model', None):
                artifacts.append((args.save_model, lambda path: save_model(result.model, path)))
            if args.report:
                reference = original if 'quality' in result.report else None
                artifacts.append((args.report, lambda path: write_report(
                    result.report, path, original=reference, synthetic=result.frame, config=config)))
            _deliver(artifacts)
            if not args.report:
                print(json_text(result.report), end='')
    except (ArithmeticError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f'mighty-synthetic: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
