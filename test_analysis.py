import unittest
import pandas as pd
from analyze import summarize


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv('pilot.csv')

    def test_pilot(self):
        results = summarize(self.data)
        self.assertEqual(results.errors.tolist(), [0, 0, 55, 0, 192, 9])
        self.assertAlmostEqual(results.iloc[3].upper95, .00718, places=4)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            summarize(pd.concat([self.data, self.data]))

    def test_neural(self):
        self.data['neural'] = False
        row = summarize(self.data).iloc[-1]
        self.assertEqual((row.wins, row.losses), (9, 0))
        self.assertAlmostEqual(row.paired_p, 2/512)

    def test_missing(self):
        self.data['neural'] = None
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_oracle(self):
        from overlap import overlap
        sample = self.data.iloc[:4].copy()
        sample['linear'] = [True, True, False, False]
        sample['neural'] = [False, True, False, True]
        row = overlap(sample).iloc[0]
        self.assertEqual(row.oracle_bler, .25)
        self.assertEqual(row.oracle_neural_call_fraction, .5)
        self.assertEqual(row.neural_only_correct, 1)

    def test_archived_run(self):
        from extract import extract
        replay = extract('V2X_paired.ipynb')
        pd.testing.assert_frame_equal(replay, pd.read_csv('gpu.csv'), check_dtype=False)
        self.assertEqual(len(replay), 92160)
        self.assertEqual(replay.groupby(['kmh','seed']).size().tolist(), [10240]*9)
        self.assertEqual(summarize(replay).errors.tolist(), [1,0,43,3760,0,94,11008,480,563])
