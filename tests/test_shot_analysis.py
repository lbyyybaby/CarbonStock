"""Scientific invariants for independent-shot evaluation and train-only matching."""
import unittest

import numpy as np

from analysis.shot_metrics import aggregate_shots, metric_summary, paired_difference
from experiments.data.prepare_release import select_matched


class ShotAnalysisTest(unittest.TestCase):
    def test_repeated_pixels_are_one_exact_shot(self):
        ids = np.array([9007199254741001,9007199254741001,9007199254741002], dtype=np.int64)
        rows = aggregate_shots(ids, [10,10,20], [0,20,30], ["a","a","b"])
        self.assertEqual([r["shot_number"] for r in rows], list(map(str, np.unique(ids))))
        self.assertEqual([r["prediction_agbd"] for r in rows], [10,30])
        spatial = aggregate_shots(ids, [10,10,20], [0,20,30], ["a","a","b"],
                                  [[2510,2500],[2530,2500],[6000,2500]])
        self.assertEqual(spatial[0]["block_id"], "x+1|y+0")
        self.assertEqual(spatial[1]["block_id"], "x+2|y+0")
        score = metric_summary([10,20], [10,30], ["a","b"], replicates=200)
        self.assertAlmostEqual(score["rmse_mean"], np.sqrt(50))
        self.assertEqual(score["mae_mean"], 5)
        with self.assertRaises(ValueError):
            aggregate_shots(ids.astype(float), [10,10,20], [0,20,30], ["a","a","b"])
        with self.assertRaises(ValueError):
            aggregate_shots(ids, [10,10,20], [0,20,30], ["a","b","b"])

    def test_paired_bootstrap_identity_and_block_dependence(self):
        y = np.arange(1,9, dtype=float)
        p = np.stack([y+np.array([0,0,0,0,20,20,20,20]), y+1], axis=1)
        groups = ["a"]*4+["b"]*4
        delta = paired_difference(y,p,p,groups,replicates=200)
        self.assertEqual((delta["rmse_delta_a_minus_b"],delta["ci_low"],delta["ci_high"]), (0,0,0))
        block = metric_summary(y,p,groups,replicates=200)
        shot = metric_summary(y,p,list(range(8)),replicates=200)
        self.assertEqual(block["n_clusters"],2)
        self.assertEqual(block["rmse_mean"],shot["rmse_mean"])
        self.assertGreater(block["rmse_ci_high"]-block["rmse_ci_low"],shot["rmse_ci_high"]-shot["rmse_ci_low"])
        self.assertEqual(block,metric_summary(y,p,groups,replicates=200))

    def test_undefined_r2_and_single_block_ci_are_explicit(self):
        result = metric_summary([10,10],[11,12],["a","a"],replicates=200)
        self.assertIsNone(result["r2_mean"])
        self.assertIsNone(result["rmse_ci_low"])

    def test_matching_equalizes_shots_and_bins_reproducibly(self):
        targets = {"large": {i:float(y) for i,y in enumerate([10]*10+[50]*12+[150]*5+[250]*3, start=100)},
                   "small": {i:float(y) for i,y in enumerate([10]*2+[50]*4+[150]*3+[250],start=200)}}
        selection, sizes = select_matched(targets,42)
        self.assertEqual(sizes,[2,4,3,1])
        self.assertEqual(len(selection["large"]),10)
        self.assertEqual(len(selection["small"]),10)
        self.assertEqual((selection,sizes),select_matched(targets,42))
        self.assertNotEqual(selection["large"],select_matched(targets,43)[0]["large"])
        for region, shots in selection.items():
            self.assertEqual(len(shots),len(set(shots)))
            self.assertTrue(set(shots) <= set(targets[region]))


if __name__ == "__main__":
    unittest.main()
