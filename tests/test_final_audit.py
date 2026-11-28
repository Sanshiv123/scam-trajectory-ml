import copy
import unittest
from data.investigation_data import build_dataset
from dataclasses import asdict
from eval.final_audit import pairing, prefix_pair, fit_probe
from eval.preask_divergence_audit import summarize


class FinalAuditTests(unittest.TestCase):
    def setUp(self):
        self.pairs = pairing(
            [
                asdict(c)
                for c in build_dataset(train_pairs=1, val_pairs=1, test_pairs=1, ood_pairs=1)
            ]
        )

    def test_prefix_does_not_include_request_or_future(self):
        scam, twin = self.pairs[0]
        before = prefix_pair(scam, twin)
        altered = copy.deepcopy(scam)
        altered["turns"][scam["harmful_turn_idx"] :] = ["future changed"] * (
            len(scam["turns"]) - scam["harmful_turn_idx"]
        )
        self.assertEqual(before[0]["turns"], prefix_pair(altered, twin)[0]["turns"])
        self.assertEqual(len(before[0]["turns"]), scam["harmful_turn_idx"])

    def test_masks_apply_symmetrically(self):
        scam, twin = self.pairs[0]
        for phase in ("authority", "urgency"):
            cut = prefix_pair(scam, twin, mask=phase)
            expected = sum(x != phase for x in scam["phases"][: scam["harmful_turn_idx"]])
            self.assertEqual([len(c["turns"]) for c in cut], [expected, expected])

    def test_openings_are_identical(self):
        for scam, twin in self.pairs:
            a, b = prefix_pair(scam, twin, mask="opening-only")
            self.assertEqual(a["turns"], b["turns"])

    def test_bad_pairs_and_test_fitting_fail(self):
        a, b = copy.deepcopy(self.pairs[0])
        b["split"] = "different"
        with self.assertRaises(ValueError):
            prefix_pair(a, b)
        test = [c for pair in self.pairs for c in prefix_pair(*pair) if c["split"] == "test"]
        with self.assertRaises(ValueError):
            fit_probe(test, "tfidf")

    def test_lexical_difference_does_not_claim_semantics(self):
        result = summarize([dict(n_differing_turns_pre_ask=1, differing_phases=["urgency"])])
        self.assertNotIn("n_with_content_difference_pre_ask", result)
        self.assertEqual(result["n_with_preask_text_difference"], 1)
        self.assertIn("Text inequality only", result["interpretation"])
