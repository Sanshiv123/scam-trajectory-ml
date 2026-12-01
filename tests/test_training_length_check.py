import json
from pathlib import Path
import unittest

import numpy as np

from data.investigation_data import build_dataset
from eval.training_length_check import mean_of, preask_auc

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "outputs/training-length-check"
RUN = ROOT / "outputs/investigation"


class TrainingLengthCheckTests(unittest.TestCase):
    def setUp(self):
        self.data = [
            c
            for c in build_dataset(train_pairs=1, val_pairs=1, test_pairs=2, ood_pairs=1)
            if c.split == "test"
        ]

    def test_preask_auc_ignores_turns_from_the_ask_onward(self):
        # Scores that separate scams only from the ask onward give no pre-ask signal.
        scores = {}
        for c in self.data:
            ask = (
                c.harmful_turn_idx
                if c.label
                else next(
                    s.harmful_turn_idx for s in self.data if s.pair_id == c.pair_id and s.label
                )
            )
            s = np.zeros(len(c.turns))
            if c.label:
                s[ask:] = 1.0
            scores[c.conv_id] = s
        self.assertEqual(preask_auc(self.data, scores), 0.5)

    def test_preask_auc_sees_signal_before_the_ask(self):
        scores = {}
        for c in self.data:
            s = np.zeros(len(c.turns))
            if c.label:
                s[: c.harmful_turn_idx] = 1.0
            scores[c.conv_id] = s
        self.assertEqual(preask_auc(self.data, scores), 1.0)

    def test_mean_of_keeps_missing_values(self):
        rows = [{"a": 1.0, "b": {"c": None}}, {"a": 3.0, "b": {"c": None}}]
        self.assertEqual(mean_of(rows), {"a": 2.0, "b": {"c": None}})

    @unittest.skipUnless((CHECK / "COMPLETE").exists(), "training-length check not run")
    def test_saved_short_refit_matches_reported_gru(self):
        summary = json.loads((CHECK / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(all(d < 1e-4 for d in summary["reproduction_max_abs_diff"].values()))
        short = min(summary["full_gru"], key=int)
        for seed, row in summary["full_gru"][short]["seeds"].items():
            saved = json.loads(
                (RUN / "synthetic/gru" / f"seed-{seed}" / "metrics.json").read_text("utf-8")
            )["0.05"]
            for split in ("test", "test_heldout_pattern", "test_slow"):
                self.assertAlmostEqual(row[split]["auc"], saved[split]["classification"]["auc"])
                self.assertAlmostEqual(
                    row[split]["early_recall"], saved[split]["earliness"]["early_recall"]
                )
                self.assertAlmostEqual(row[split]["fpr"], saved[split]["false_positives"]["fpr"])


if __name__ == "__main__":
    unittest.main()
