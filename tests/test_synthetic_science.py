# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference fixtures for the scientific workflow and its installed entry points."""
import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'app/personal'
sys.path.insert(0, str(APP))

from operations import Cancelled, job
from synthetic import (describe, from_schema, generate, inject_errors, load_model, read_table,
                       sample, save_model, validate, write_config, write_table)
from synthetic.benchmark import benchmark, monte_carlo
from synthetic.core import fit
from synthetic.redcap import branching, format_records, read_dictionary
from synthetic.reports import write_report


def reference(size=600):
    rng = np.random.default_rng(730)
    x = rng.normal(0, 2, size)
    y = 1.7 * x + rng.normal(0, .5, size)
    flag = x > 0
    mask = rng.random(size) < .15
    missing_a = pd.Series(x, dtype='Float64').mask(mask)
    missing_b = pd.Series(y, dtype='Float64').mask(mask)
    return pd.DataFrame({
        'record_id': pd.Series([f'ID-{i:04d}' for i in range(size)], dtype='string'),
        'email': ['test@example.invalid'] * size,
        'x': x, 'y': y, 'grade': np.digitize(x, [-1, 1]), 'target': flag,
        'rare': rng.choice(['ordinary', 'rare'], size, p=[.97, .03]),
        'missing_a': missing_a, 'missing_b': missing_b,
        'day': pd.date_range('2022-01-01', periods=size, freq='D', tz='America/Argentina/Buenos_Aires'),
    })


class FidelityTests(unittest.TestCase):
    def test_cpu_copula_outperforms_independent_on_known_relationship(self):
        original = reference()
        synth = generate(original, 3500, seed=408)
        baseline = generate(original, 3500, seed=408, engine='independent')
        self.assertEqual(len(synth.frame), 3500)
        self.assertGreater(synth.frame.x.corr(synth.frame.y), .93)
        self.assertLess(abs(baseline.frame.x.corr(baseline.frame.y)), .07)
        self.assertEqual(synth.report['algorithm'], 'gaussian-copula')
        self.assertEqual(synth.frame.grade.dtype, original.grade.dtype)
        self.assertEqual(synth.frame.day.dtype, original.day.dtype)
        self.assertNotIn('email', synth.frame)
        self.assertTrue(synth.frame.record_id.is_unique)
        self.assertFalse(synth.frame.record_id.isin(original.record_id).any())
        self.assertTrue(synth.frame.missing_a.isna().equals(synth.frame.missing_b.isna()))
        self.assertLess(synth.report['quality']['univariate'][0]['ks_statistic'], .08)
        self.assertAlmostEqual(synth.frame.rare.eq('rare').mean(), original.rare.eq('rare').mean(), delta=.02)
        pairs = synth.report['quality']['pairs']
        match = next(pair for pair in pairs if pair['left'] == 'x' and pair['right'] == 'y')
        self.assertLess(match['absolute_differences']['pearson'], .03)
        self.assertIn('mutual_information_nats', match['reference'])

    def test_seeded_saved_model_and_protected_files(self):
        original = reference(80)
        model = fit(original, seed=121)
        expected = sample(model, 95).frame
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            save_model(model, path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            restored = load_model(path)
            pd.testing.assert_frame_equal(expected, sample(restored, 95).frame)
            self.assertFalse(expected.equals(sample(restored, 95, seed=122).frame))
            with self.assertRaises(FileExistsError):
                save_model(model, path)
            content = json.loads(path.read_text())
            content['model']['state']['factor'] = [[1]]
            altered = path.with_name('invalid.json')
            write_config(altered, content)
            with self.assertRaisesRegex(ValueError, 'factor'):
                load_model(altered)

    def test_profile_metadata_and_special_missing_codes(self):
        original = reference(100)
        original['question'] = pd.Series([0, 1, 2, 999] * 25, dtype='Int64')
        config = {'columns': {'question': {'missing_codes': [999], 'kind': 'ordinal',
                                           'categories': [2, 1, 0], 'output_name': 'response'},
                              'email': {'sensitive': True}}}
        profile = describe(original, config)
        spec = next(item for item in profile['columns'] if item['name'] == 'question')
        self.assertEqual(spec['missing'], 25)
        self.assertEqual(spec['unique'], 3)
        self.assertNotIn('test@example.invalid', json.dumps(profile))
        result = generate(original, 500, config=config)
        self.assertTrue(result.frame.response.cat.ordered)
        self.assertEqual(list(result.frame.response.cat.categories), [2, 1, 0])
        self.assertNotIn(999, result.frame.response.dropna().tolist())
        self.assertAlmostEqual(result.frame.response.isna().mean(), .25, delta=.07)
        default = describe(pd.DataFrame({'code': [0., 1., 2., 0.]}))
        self.assertEqual(default['columns'][0]['kind'], 'discrete')

    def test_conditions_quotas_and_bounded_impossibility(self):
        original = reference()
        config = {'conditions': [{'column': 'x', 'op': 'gt', 'value': -1}],
                  'quotas': [{'when': {'column': 'target', 'value': True}, 'proportion': .3}],
                  'subgroups': {'positive': {'column': 'target', 'value': True}}}
        run = generate(original, 400, config=config)
        self.assertTrue(run.frame.x.gt(-1).all())
        self.assertEqual(int(run.frame.target.sum()), 120)
        self.assertEqual(run.report['quality']['subgroups'][0]['synthetic_rows'], 120)
        with self.assertRaisesRegex(ValueError, 'could not be met'):
            generate(original, 40, config={'max_batches': 2,
                'conditions': [{'column': 'x', 'op': 'gt', 'value': 1000}]})

    def test_group_missingness_preserves_different_rates_and_joint_masks(self):
        rng = np.random.default_rng(122)
        code = rng.integers(0, 2, 3000)
        mask = rng.random(len(code)) < np.where(code == 0, .05, .65)
        frame = pd.DataFrame({'subtype': code, 'test_a': pd.Series(rng.normal(size=len(code))).mask(mask),
                              'test_b': pd.Series(rng.normal(size=len(code))).mask(mask)})
        conditional = generate(frame, 4000, seed=23)
        global_masks = generate(frame, 4000, seed=23, config={'engine_options': {'missing_policy': 'joint'}})
        expected = frame.test_a.isna().groupby(frame.subtype).mean()
        actual = conditional.frame.test_a.isna().groupby(conditional.frame.subtype).mean()
        baseline = global_masks.frame.test_a.isna().groupby(global_masks.frame.subtype).mean()
        np.testing.assert_allclose(actual, expected, atol=.04)
        self.assertLess(abs(baseline[0] - baseline[1]), .05)
        self.assertTrue(conditional.frame.test_a.isna().equals(conditional.frame.test_b.isna()))
        self.assertEqual(conditional.report['missingness']['group_columns'], ['subtype'])
        self.assertEqual(conditional.report['missingness']['selection'], 'automatic')
        evidence = conditional.report['quality']['missingness_by_group']
        self.assertEqual(evidence['group_columns'], ['subtype'])
        self.assertEqual(len(evidence['groups']), 2)

    def test_group_missingness_explicit_combinations_and_model_reuse(self):
        rng = np.random.default_rng(152)
        groups = [('a', 'u', 180), ('a', 'v', 180), ('b', 'u', 180), ('b', 'v', 16)]
        records = []
        for arm, subtype, size in groups:
            probability = .85 if arm == 'a' and subtype == 'u' or arm == 'b' and subtype == 'v' else .07
            values = pd.Series(rng.normal(size=size)).mask(rng.random(size) < probability)
            records.append(pd.DataFrame({'arm': arm, 'subtype': subtype, 'score': values}))
        frame = pd.concat(records, ignore_index=True)
        config = {'engine_options': {'missing_by': ['arm', 'subtype']},
                  'columns': {'arm': {'output_name': 'group'}}}
        result = generate(frame, 2000, config=config)
        info = result.report['missingness']
        self.assertEqual(info['group_columns'], ['group', 'subtype'])
        self.assertEqual(info['estimated_groups'], 3)
        self.assertEqual(info['fallback_reference_rows'], 16)
        rates = result.report['quality']['missingness_by_group']['groups']
        self.assertGreater(next(item for item in rates if item['key'] == ['a', 'u'])['rates'][0]['synthetic'], .7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.json'
            save_model(result.model, path)
            restored = load_model(path)
            pd.testing.assert_frame_equal(result.frame, sample(restored, 2000).frame)
            invalid = json.loads(path.read_text())
            invalid['model']['state']['missing_conditioning']['groups'][0]['indices'][0] = -1
            bad = Path(folder) / 'invalid.json'
            write_config(bad, invalid)
            with self.assertRaisesRegex(ValueError, 'conditional missingness'):
                load_model(bad)

    def test_small_group_evidence_defaults_to_global_joint_patterns(self):
        frame = pd.DataFrame({'group': [0, 0, 0, 1, 1, 1],
                              'score': pd.Series([1, 2, 3, None, None, None], dtype='Float64')})
        result = generate(frame, 100)
        self.assertEqual(result.report['missingness']['effective_policy'], 'joint')
        self.assertEqual(result.report['missingness']['estimated_groups'], 0)
        broken = frame.assign(group=pd.Series([0, 0, None, 1, 1, 1], dtype='Int64'))
        with self.assertRaisesRegex(ValueError, 'complete categorical or discrete'):
            generate(broken, 100, config={'engine_options': {'missing_by': ['group']}})

    def test_small_data_and_joint_missingness(self):
        frame = pd.DataFrame({'single': pd.Series([1, None], dtype='Int64'),
                              'flag': pd.Series([True, None], dtype='boolean'),
                              'all_na': pd.Series([None, None], dtype='string')})
        result = generate(frame, 40)
        self.assertTrue(result.frame.all_na.isna().all())
        self.assertTrue(result.frame.single.isna().equals(result.frame.flag.isna()))

    def test_can_cancel_before_next_stage(self):
        stop = threading.Event()
        phases = []

        def progress(phase):
            phases.append(phase)
            if phase == 'synthetic-sample':
                stop.set()

        with self.assertRaises(Cancelled), job(stop, progress):
            generate(reference(), 1000)
        self.assertIn('synthetic-fit', phases)
        self.assertIn('synthetic-sample', phases)


class SimulationTests(unittest.TestCase):
    def schema(self):
        return {'rows': 1000, 'columns': {
            'person': {'kind': 'identifier'},
            'severity': {'categories': [0, 1, 2], 'probabilities': [.2, .6, .2]},
            'x': {'distribution': {'name': 'normal', 'parameters': {'scale': 2}}},
            'y': {'distribution': {'name': 'normal', 'parameters': {'loc': 2, 'scale': 2}},
                  'conditional': [{'when': {'column': 'severity', 'value': 2},
                                   'draw': {'distribution': {'name': 'normal', 'parameters': {'loc': 5}}}}]},
            'derived': {'derived': {'op': 'add', 'args': [{'column': 'x'}, {'column': 'y'}]}},
            'mcar': {'constant': 1, 'missing': .3},
            'mar': {'constant': 1, 'missing': {'mechanism': 'mar', 'rate': 1,
                                              'when': {'column': 'severity', 'value': 2}}},
            'mnar': {'distribution': {'name': 'uniform'}, 'missing': {'mechanism': 'mnar', 'rate': 1,
                                        'when': {'column': 'mnar', 'op': 'gt', 'value': .6}}}},
            'correlations': [['x', 'y', .9]],
            'constraints': [{'type': 'unique', 'columns': ['person']}]
        }

    def test_schema_conditions_correlations_derived_and_missingness(self):
        schema = self.schema()
        frame = from_schema(schema, seed=291).frame
        self.assertEqual(len(frame), 1000)
        self.assertTrue(frame.person.is_unique)
        self.assertGreater(frame.x.corr(frame.y), .6)
        self.assertGreater(frame[frame.severity == 2].y.mean(), 4.5)
        np.testing.assert_allclose(frame.derived, frame.x + frame.y)
        self.assertAlmostEqual(frame.mcar.isna().mean(), .3, delta=.045)
        self.assertTrue(frame.mar.isna().equals(frame.severity.eq(2)))
        self.assertLessEqual(frame.mnar.max(), .6)
        pd.testing.assert_frame_equal(frame, from_schema(schema, seed=291).frame)

    def test_repair_warn_stop_and_reject_counting(self):
        columns = {'x': {'constant': 5}, 'y': {'constant': 2}}
        expression = {'column': 'x', 'op': 'le', 'other': 'y'}
        rule = {'assert': expression, 'action': 'repair', 'set': {'y': {'column': 'x'}}}
        result = from_schema({'columns': columns, 'constraints': [rule]}, 10)
        self.assertTrue(result.frame.x.equals(result.frame.y))
        self.assertGreaterEqual(result.report['repaired_candidates'], 10)
        self.assertEqual(result.report['constraints'][0]['output_violations'], 0)
        warn = from_schema({'columns': columns, 'constraints': [rule | {'action': 'warn'}]}, 10)
        self.assertEqual(warn.report['constraints'][0]['output_violations'], 10)
        with self.assertRaisesRegex(ValueError, 'Constraint failed'):
            from_schema({'columns': columns, 'constraints': [rule | {'action': 'stop'}]}, 10)
        with self.assertRaisesRegex(ValueError, 'could not be met'):
            from_schema({'columns': columns, 'max_batches': 2, 'constraints': [rule | {'action': 'reject'}]}, 10)

    def test_invalid_math_and_derived_cycles(self):
        schema = {'columns': {name: {'distribution': {'name': 'normal'}} for name in 'xyz'},
                  'correlations': [['x', 'y', .99], ['y', 'z', .99], ['x', 'z', -.99]]}
        with self.assertRaisesRegex(ValueError, 'semidefinite'):
            from_schema(schema, 10)
        columns = {'x': {'derived': {'op': 'add', 'args': [{'column': 'y'}, 1]}},
                   'y': {'derived': {'op': 'add', 'args': [{'column': 'x'}, 1]}}}
        with self.assertRaisesRegex(ValueError, 'Circular dependency'):
            from_schema({'columns': columns | {'z': {'constant': 0}}}, 10)
        with self.assertRaisesRegex(ValueError, 'shape and scale'):
            from_schema({'columns': {'x': {'distribution': {'name': 'beta', 'parameters': {'a': -1}}}}}, 10)

    def test_monte_carlo_scenarios_and_error_ledger(self):
        config = {'columns': {'x': {'constant': 1}}, 'summaries': ['x'],
                  'scenarios': {'baseline': {}, 'changed': {'columns': {'x': {'constant': 5}}}}}
        scenarios = monte_carlo(config, rows=20, seeds=(1, 2))['scenarios']
        self.assertEqual(scenarios['baseline']['column_means_between_seeds']['x']['mean'], 1)
        self.assertEqual(scenarios['changed']['column_means_between_seeds']['x']['mean'], 5)
        original = reference(30)
        errors = [{'type': 'range', 'columns': ['x'], 'rate': .2},
                  {'type': 'impossible_date', 'columns': ['day'], 'rate': .1},
                  {'type': 'duplicate', 'rate': .1}]
        result, ledger = inject_errors(original, errors, seed=10)
        self.assertEqual(len(result), 33)
        self.assertEqual(sum(item['type'] == 'range' for item in ledger), 6)
        for item in ledger:
            if item['type'] == 'duplicate':
                self.assertEqual(result.iloc[item['source_row']].to_json(), result.iloc[item['row']].to_json())
            elif item['type'] == 'range':
                self.assertEqual(item['original'], original.iloc[item['row']].x)
                self.assertEqual(item['injected'], result.iloc[item['row']].x)
        self.assertFalse(original.day.astype(str).str.startswith('2025-02-30').any())


class QualityAndIntegrationTests(unittest.TestCase):
    def test_privacy_metrics_and_thresholds(self):
        first = pd.DataFrame({'x': [0, 1, 2, 3, 4], 'type': ['a', 'b', 'b', 'b', 'b']})
        second = pd.DataFrame({'x': [0, 0, 2, 9], 'type': ['a', 'a', 'b', 'c']})
        report = validate(first, second, config={'thresholds': {'total_variation': .1},
                                                 'privacy': {'quasi_identifiers': ['x', 'type'], 'rare_count': 1}})
        risk = report['privacy']
        self.assertEqual(risk['exact_match_rows'], 3)
        self.assertEqual(risk['rare_combinations']['synthetic_matches'], 3)
        self.assertEqual(risk['synthetic_duplicate_rows'], 1)
        self.assertGreaterEqual(risk['dcr']['median'], 0.)
        self.assertIsNone(risk['formal_guarantee'])
        self.assertFalse(report['quality']['thresholds'][0]['ok'])

    def test_disclosure_uses_a_partition_reserved_before_fit(self):
        frame = reference(200)[['x', 'y', 'target']]
        report = generate(frame, 250, config={'privacy': {
            'membership': True, 'holdout': .20, 'attribute': {'target': 'target', 'features': ['x', 'y']}}}).report
        self.assertEqual(report['quality']['reference_rows'], 160)
        self.assertEqual(report['quality']['reference_kind'], 'training-partition')
        membership = report['privacy']['membership_distance_auc']
        self.assertEqual(membership['nonmembers'], 40)
        self.assertGreaterEqual(membership['roc_auc'], 0.)
        self.assertLessEqual(membership['roc_auc'], 1.)
        attribute = report['privacy']['attribute_nearest_neighbor']
        self.assertEqual(attribute['holdout_rows'], 40)
        self.assertGreater(attribute['accuracy'], attribute['baseline_accuracy'])

    @unittest.skipUnless(find_spec('ctgan') and find_spec('torch'), 'optional CTGAN and PyTorch are unavailable')
    def test_neural_adapters_on_cpu(self):
        frame = reference(100)[['record_id', 'x', 'grade', 'rare', 'day']]
        settings = {'engine_options': {'epochs': 1, 'batch_size': 20, 'device': 'cpu'},
                    'conditions': [{'column': 'rare', 'value': 'ordinary'}]}
        for engine in ('ctgan', 'tvae'):
            with self.subTest(engine=engine):
                result = generate(frame, 35, engine=engine, config=settings, evaluate=False)
                self.assertEqual(len(result.frame), 35)
                self.assertEqual(result.frame.day.dtype, frame.day.dtype)
                self.assertTrue(result.frame.rare.eq('ordinary').all())
                self.assertTrue(result.frame.record_id.is_unique)
                self.assertIn('torch', result.report['versions'])

    @unittest.skipUnless(find_spec('pyreadstat'), 'optional pyreadstat is unavailable')
    def test_statistical_format_label_roundtrip(self):
        import pyreadstat

        frame = pd.DataFrame({'measure': [1., 2., 999.], 'grade': [0, 1, 2]})
        frame.attrs['scientific_metadata'] = {'column_names_to_labels': {'measure': 'Example measure'},
                                              'variable_value_labels': {'grade': {0: 'Low', 1: 'Mid', 2: 'High'}},
                                              'missing_ranges': {'measure': [999]}}
        suffixes = ['sav', 'dta', 'xpt']
        if hasattr(pyreadstat, 'write_sas7bdat'):
            suffixes.append('sas7bdat')
        with tempfile.TemporaryDirectory() as directory:
            for suffix in suffixes:
                with self.subTest(suffix=suffix):
                    path = Path(directory) / f'data.{suffix}'
                    write_table(frame, path)
                    recovered = read_table(path)
                    self.assertEqual(len(recovered), 3)
                    self.assertEqual(recovered.attrs['scientific_metadata']['column_names_to_labels']['measure'],
                                     'Example measure')
                    if suffix in ('dta', 'sav'):
                        self.assertEqual(recovered.attrs['scientific_metadata']['variable_value_labels']['grade'][0],
                                         'Low')
                    if suffix == 'sav':
                        self.assertEqual(recovered.measure.iloc[-1], 999)
                        self.assertEqual(recovered.attrs['scientific_metadata']['missing_ranges']['measure'][0]['lo'],
                                         999)

    @unittest.skipUnless(find_spec('sklearn'), 'optional scikit-learn is unavailable')
    def test_prediction_uses_a_real_holdout(self):
        frame = reference(360)
        run = generate(frame, 600, config={'utility': {'target': 'target', 'holdout': .25},
                                            'columns': {'day': {'exclude': True}}})
        self.assertEqual(run.report['quality']['reference_rows'], 270)
        scores = run.report['utility']
        self.assertEqual(scores['holdout_rows'], 90)
        self.assertGreater(scores['TRTR']['accuracy'], .95)
        self.assertGreater(scores['TSTR']['accuracy'], .85)
        self.assertNotIn('email', scores['features'])

    def test_benchmark_seeds_and_offline_generation(self):
        frame = reference(90)
        with patch('socket.socket', side_effect=AssertionError('Unexpected network socket')):
            runs = benchmark(frame, 150, seeds=(7, 8), priorities=('mean_ks',))
        self.assertEqual(runs['priorities'], ['mean_ks'])
        self.assertEqual(len(runs['runs']), 4)
        self.assertTrue(all('error' not in run for run in runs['runs']))
        self.assertEqual(set(runs['summary']), {'independent', 'gaussian-copula'})

    def test_read_and_write_main_formats(self):
        frame = pd.DataFrame({'value': pd.Series([1, None, 3], dtype='Int64'),
                              'code': pd.Series(['001', '002', None], dtype='string')})
        with tempfile.TemporaryDirectory() as directory:
            for ext in ['csv', 'tsv', 'xlsx', 'parquet', 'json', 'arrow', 'feather', 'sqlite']:
                with self.subTest(ext=ext):
                    path = Path(directory) / f'data.{ext}'
                    write_table(frame, path)
                    restored = read_table(path, strings=['code'])
                    self.assertEqual(restored.code.iloc[0], '001')
                    self.assertEqual(int(restored.value.isna().sum()), 1)
                    with self.assertRaises(FileExistsError):
                        write_table(frame, path)
            localized = Path(directory) / 'latin.csv'
            localized.write_bytes('código;decimal;fecha\n001;1,5;11/12/2026\n'.encode('latin-1'))
            restored = read_table(localized, encoding='latin-1', separator=';', decimal=',',
                                  strings=['código'], dates=['fecha'], date_format='%d/%m/%Y')
            self.assertEqual(restored.iloc[0].tolist(), ['001', 1.5, pd.Timestamp('2026-12-11')])

    def test_redcap_dictionary_generation(self):
        header = ['Variable / Field Name', 'Form Name', 'Field Type', 'Field Label',
                  'Choices, Calculations, OR Slider Labels', 'Branching Logic (Show field only if...)',
                  'Text Validation Type OR Show Slider Number', 'Text Validation Min', 'Text Validation Max']
        records = [['pid', 'survey', 'text', 'ID', '', '', '', '', ''],
                   ['group', 'survey', 'radio', 'Group', '0, No | 1, Yes', '', '', '', ''],
                   ['items', 'survey', 'checkbox', 'Items', '1, Apple | 2, Pear', '', '', '', ''],
                   ['score', 'survey', 'text', 'Score', '', "[group] = '1' and ([items(1)] = '1' or [items(2)] = '1')",
                    'integer', '0', '30'],
                   ['scaled', 'survey', 'calc', 'Scaled', '[score] * 2', '', '', '', '']]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dictionary.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(records)
            schema = read_dictionary(path)
            self.assertEqual(schema['redcap']['unsupported'], [])
            records = format_records(from_schema(schema, 100).frame, schema,
                                     event='visit_1_arm_1', instrument='survey', repeat_instance=1)
            self.assertTrue(records.pid.is_unique)
            self.assertIn('items___2', records)
            self.assertTrue(records.redcap_event_name.eq('visit_1_arm_1').all())
            self.assertTrue(records.loc[records.group.eq(0), 'score'].isna().all())
            self.assertTrue(records.scaled.equals(records.score * 2))
            self.assertEqual(branching("[group] <> ''")['op'], 'present')

    def test_cli_start_to_finish_and_stage(self):
        original = reference(85).drop(columns='day')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dataset = folder / 'reference.csv'
            original.to_csv(dataset, index=False)
            before = dataset.read_bytes()
            target, report = folder / 'result.csv', folder / 'metrics.json'
            env = os.environ | {'PYTHONPATH': str(APP)}
            run = subprocess.run([sys.executable, '-m', 'synthetic', 'generate',
                                  '--input', str(dataset), '--output', str(target), '--report', str(report),
                                  '--seed', '42', '--rows', '120'], env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(read_table(target)), 120)
            self.assertEqual(json.loads(report.read_text())['algorithm'], 'gaussian-copula')
            self.assertEqual(dataset.read_bytes(), before)
            bad, orphan = folder / 'unsupported.bin', folder / 'orphan.json'
            failed = subprocess.run([sys.executable, '-m', 'synthetic', 'generate',
                                     '--input', str(dataset), '--output', str(bad), '--save-model', str(orphan),
                                     '--rows', '20'], env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(bad.exists() or orphan.exists())
            # The ISO installer belongs to the distribution repository.
            if not (ROOT / 'scripts/stage-personal.py').exists():
                return
            stage = folder / 'root'
            subprocess.run([sys.executable, str(ROOT/'scripts/stage-personal.py'),
                            '--target', str(stage)], capture_output=True, check=True)
            installed = stage/'usr/local/share/mighty/personal'
            subprocess.run([sys.executable, '-m', 'synthetic', 'engines'], capture_output=True, check=True,
                           env=os.environ | {'PYTHONPATH': str(installed)})
            launcher = stage/'usr/local/bin/mighty-synthetic'
            self.assertTrue(launcher.stat().st_mode & 0o111)
            subprocess.run(['sh', '-n', str(launcher)], check=True)

    @unittest.skipUnless(find_spec('matplotlib'), 'optional matplotlib is unavailable')
    def test_local_html_is_self_contained_and_escaped(self):
        original = reference(70)[['x', 'y']].rename(columns={'x': '<script>unsafe</script>'})
        run = generate(original, 100)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'report.html'
            write_report(run.report, path, original=original, synthetic=run.frame)
            page = path.read_text()
        self.assertIn('data:image/png;base64,', page)
        self.assertIn('&lt;script&gt;unsafe&lt;/script&gt;', page)
        self.assertNotIn('<script>', page)


if __name__ == '__main__':
    unittest.main()
