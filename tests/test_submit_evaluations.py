import tempfile
import unittest
from pathlib import Path

from experiments.evaluation.submit_evaluations import discover_runs, submit


class SubmitEvaluationsTest(unittest.TestCase):
    def test_discovery_requires_every_training_job_exactly_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for job in (101, 102):
                run = root / f"run-{job}"
                run.mkdir()
                (run / "slurm_job_id.txt").write_text(f"{job}\n", encoding="utf-8")
            self.assertEqual(
                [job for job, _ in discover_runs(root, 101, 102)], [101, 102]
            )
            with self.assertRaisesRegex(ValueError, r"missing=\[103\]"):
                discover_runs(root, 101, 103)

    def test_dry_run_is_dependency_bound_and_does_not_write_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / "evaluate.slurm"
            script.write_text("#!/bin/bash\n", encoding="utf-8")
            run = root / "run"
            run.mkdir()
            records = submit(root, [(42, run)], script, dry_run=True)
            self.assertEqual(records[0]["dependency"], "afterok:42")
            self.assertIn("--dependency=afterok:42", records[0]["command"])
            self.assertFalse((run / "evaluation_job_id.txt").exists())


if __name__ == "__main__":
    unittest.main()
