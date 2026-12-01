"""Submission-report integration checks using the completed saved evidence."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "outputs/training-length-verified"


@unittest.skipUnless(importlib.util.find_spec("reportlab"), "optional report dependencies required")
class FinalReportTests(unittest.TestCase):
    def test_generated_submission_retains_verified_training_and_context(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "report.pdf"
            markdown = Path(directory) / "report.md"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "reporting.final_report",
                    "--out",
                    str(out),
                    "--markdown",
                    str(markdown),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("5. Training length, early warning and supervision", text)
            self.assertIn("0.782", text)
            self.assertIn("all 30 new fits retain weights", text)
            self.assertIn("Related work", text)
            self.assertNotIn("sanchu/final-submission", text)
            proof = json.loads(out.with_suffix(".provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), proof["pdf_sha256"])
            self.assertEqual(
                hashlib.sha256(markdown.read_bytes()).hexdigest(), proof["markdown_sha256"]
            )
            for name, digest in proof["inputs"].items():
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)

    def test_changed_training_summary_cannot_generate_a_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            check = root / "tampered"
            check.mkdir()
            shutil.copy2(CHECK / "verification.json", check / "verification.json")
            (check / "COMPLETE").write_text("test", encoding="utf-8")
            summary = json.loads((CHECK / "summary.json").read_text(encoding="utf-8"))
            summary["full_gru"]["1000"]["mean"]["test"]["auc"] = 1.0
            (check / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            out = root / "report.pdf"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "reporting.final_report",
                    "--training-check",
                    str(check),
                    "--out",
                    str(out),
                    "--markdown",
                    str(root / "report.md"),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Training summary differs from verified evidence", result.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
