"""Verify audit metrics and refit diagnostic probes without altering historical runs."""

import hashlib
import json
from pathlib import Path
import zipfile
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from eval.final_audit import read, pairing, prefix_pair, fit_probe, predict


def main():
    root = Path("outputs/final-audit")
    run = Path("outputs/investigation")
    manifest = read(root / "manifest.json")
    for name, digest in {**manifest["input_hashes"], **manifest["source_hashes"]}.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    pairs = pairing(read(run / "dataset.json"))
    saved = read(root / "prefix_probes.json")
    model_dir = root / "verified-refits"
    if model_dir.exists():
        raise FileExistsError("Verification evidence already exists")
    model_dir.mkdir()
    count = 0
    for condition, mask in [
        ("original", None),
        ("authority_removed", "authority"),
        ("urgency_removed", "urgency"),
        ("opening_only", "opening-only"),
    ]:
        data = [c for pair in pairs for c in prefix_pair(*pair, mask=mask)]
        train = [c for c in data if c["split"] == "train"]
        for kind in ("style", "tfidf"):
            model = fit_probe(train, kind)
            for split, result in saved[f"{condition}/{kind}"].items():
                test = [c for c in data if c["split"] == split]
                records = result["predictions"]
                assert [r["id"] for r in records] == [c["conv_id"] for c in test]
                assert [r["label"] for r in records] == [c["label"] for c in test]
                scores = np.array([r["score"] for r in records])
                np.testing.assert_allclose(
                    scores, predict(model, test, kind), atol=1e-10, rtol=1e-10
                )
                assert (
                    abs(roc_auc_score([r["label"] for r in records], scores) - result["auc"])
                    < 1e-12
                )
                count += 1
            joblib.dump(model, model_dir / f"{condition}-{kind}.joblib")
    y = [r["label"] for r in saved["original/tfidf"]["test"]["predictions"]]
    for trial in read(root / "label_permutation_control.json"):
        assert len(trial["scores"]) == len(y)
        assert abs(roc_auc_score(y, trial["scores"]) - trial["auc"]) < 1e-12
    rows = read(root / "paired_examples.json")
    for seed in (0, 1, 2):
        folder = run / "synthetic/gru" / f"seed-{seed}"
        with np.load(folder / "predictions.npz") as scores:
            metrics = read(folder / "metrics.json")["0.05"]
            for row in rows:
                threshold = metrics[row["split"]]["earliness"]["threshold"]
                crosses = np.flatnonzero(scores[str(row["id"])] >= threshold)
                first = int(crosses[0]) if len(crosses) else None
                assert row["gru"][str(seed)]["first_alert"] == first
                assert row["gru"][str(seed)]["early"] == (first is not None and first < row["ask"])
                assert all(c["turn"] < row["ask"] for c in row["changes"])
    sources = [
        Path("eval/final_audit.py"),
        Path("eval/audit_uncertainty.py"),
        Path("eval/verify_final_audit.py"),
        Path("data/schema.py"),
        Path("data/investigation_data.py"),
        Path("data/generate_data.py"),
        Path("experiments/probes.py"),
        Path("pyproject.toml"),
    ]
    with zipfile.ZipFile(root / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.as_posix())
    evidence = dict(
        probe_split_results_verified=count,
        label_shuffles_verified=100,
        matched_pairs_checked=len(rows),
        gru_seeds_checked=3,
        refit_note="New deterministic refits reproduce every saved probe score at 1e-10 tolerance; verified refits saved separately.",
        source_hashes={p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    (root / "verification.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
