"""Standalone regression tests. Run with python -m unittest test_atlas_water."""
import json
import os
import subprocess
import unittest
from unittest.mock import patch

import atlas_water as water


class TestWater(unittest.TestCase):
    def setUp(self):
        water._estimate.cache_clear()

    def test_catalog_without_worker(self):
        with patch.object(water, '_estimate', side_effect=AssertionError):
            catalog = water._weights()['library']
            self.assertEqual(len(catalog), 51)
            for rec in catalog:
                out = water.predict(rec['smiles'])
                self.assertEqual(out['value'], rec['V'])
                self.assertEqual(out['source'], 'literature')
                self.assertEqual(out['observed'], rec)
                self.assertIsNone(out['abs_error_90pct_V'])
                json.dumps(out, allow_nan=False)
            self.assertEqual(water.predict('C1=CC=C(C=C1)N')['value'], 1.02)
            self.assertEqual(water.predict('CN(C)c1ccccc1')['value'], .87)

    def test_provenance_and_validation_split(self):
        w = water._weights()
        self.assertEqual(w['version'], 'Aq-2')
        self.assertEqual(sum(r['in_fit'] for r in w['library']), 40)
        self.assertEqual(len({r['smiles'] for r in w['library']}), 51)
        self.assertEqual(sum(r['type'] == 'cycle' for r in w['library']), 10)
        self.assertEqual(water.predict('OC1=CC=CC=C1')['observed']['type'], 'cycle')
        self.assertEqual(water.predict('Oc1ccc(O)cc1')['value'], 1.07)
        held = water.predict('CC(=O)c1ccc(O)cc1')
        self.assertFalse(held['observed']['in_fit'])
        self.assertLess(held['max_similarity'], 1)
        self.assertEqual(held['value'], 1.59)
        self.assertEqual(water.predict('COc1cc(C=O)ccc1O')['domain'], 'outside')
        self.assertEqual(water.predict('CSc1ccccc1')['value'], 1.51)
        self.assertEqual(water.predict('Cc1ccc(Sc2ccccc2)cc1')['domain'], 'outside')
        self.assertEqual(water.predict('CN(C)c1ccc(N(C)C)cc1')['observed']['type'], 'compilation')

    def test_unsupported(self):
        for sm in [None, '', 'CCO', 'COc1ccccc1.other', 'Nc1ccccc1.Cl',
                   '[NH3+]c1ccccc1', '[O]c1ccccc1', 'CCn1c2ccccc2c2ccccc21',
                   'Oc1ccccc1-c1ccccc1', 'C' * 513]:
            out = water.predict(sm)
            self.assertIsNone(out['value'])
            self.assertEqual(out['source'], 'withheld')
            self.assertTrue(out['reason'])

    def test_errors_are_not_cached(self):
        sm = 'COc1cccc(F)c1'
        with patch.object(water.subprocess, 'run', side_effect=[
                subprocess.TimeoutExpired('worker', 12), OSError('test'),
                subprocess.CompletedProcess([], 0, 'nan'),
                subprocess.CompletedProcess([], 0, '1.7855')]) as run:
            for _ in range(3):
                self.assertIsNone(water.predict(sm)['value'])
            self.assertEqual(water.predict(sm)['value'], 1.7855)
            self.assertEqual(water.predict(sm)['value'], 1.7855)
            self.assertEqual(run.call_count, 4)
            self.assertEqual(run.call_args.kwargs['env']['OMP_NUM_THREADS'], '1')

    def test_missing_model(self):
        with patch.object(water, '_weights', side_effect=ValueError):
            self.assertIsNone(water.predict('Nc1ccccc1')['value'])

    def test_model(self):
        threads = os.environ.get('OMP_NUM_THREADS')
        for sm, expected in [('Nc1ccc(F)cc1', 1.1053), ('COc1cccc(F)c1', 1.6982),
                             ('COc1ccccc1O', 1.3215), ('COc1cccc(OC)c1O', 1.2582),
                             ('Oc1ccccc1O', 1.2881)]:
            out = water.predict(sm)
            self.assertEqual(out['source'], 'model', out['reason'])
            self.assertAlmostEqual(out['value'], expected, delta=.001)
            self.assertEqual(out['abs_error_90pct_V'], .2913)
            self.assertEqual(out['scaffold_holdout_MAE_V'], .1162)
            self.assertIsNone(out['observed'])
            json.dumps(out, allow_nan=False)
        self.assertEqual(os.environ.get('OMP_NUM_THREADS'), threads)


if __name__ == '__main__':
    unittest.main()
