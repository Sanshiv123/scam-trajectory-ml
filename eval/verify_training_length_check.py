"""Reload every longer-training weight file and replay saved evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from data.schema import Conversation
from eval.evaluate import full_report
from eval.training_length_check import mean_of, summarize
from experiments.training import score_gru
from models.trajectory_model import TrajectoryModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal(actual, expected, path="root"):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys(), path
        for key in actual:
            equal(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(actual, list):
        assert len(actual) == len(expected), path
        for i, value in enumerate(actual):
            equal(value, expected[i], f"{path}/{i}")
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        assert np.isclose(actual, expected, atol=1e-10, rtol=0), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def verify(run, check):
    assert (check / "COMPLETE").exists(), "Training must finish first"
    manifest = read(check / "manifest.json")
    for name, digest in manifest["input_hashes"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    with zipfile.ZipFile(check / "source.zip") as archive:
        for name, digest in manifest["source_hashes"].items():
            archived = archive.read(name)
            assert hashlib.sha256(archived).hexdigest() == digest, name
            assert archived.replace(b"\r\n", b"\n") == Path(name).read_bytes().replace(
                b"\r\n", b"\n"
            ), name
    data = [Conversation(**c) for c in read(run / "dataset.json")]
    by = {s: [c for c in data if c.split == s] for s in {c.split for c in data}}
    with np.load(run / "frozen_emotion_features.npz") as z:
        feats = {c.conv_id: z[str(c.conv_id)] for c in data}
    summary = read(check / "summary.json")
    expected_folders = {}
    for updates, rows in summary["full_gru"].items():
        for seed, row in rows["seeds"].items():
            expected_folders[f"full/updates-{updates}/seed-{seed}"] = row
        equal(mean_of(list(rows["seeds"].values())), rows["mean"])
    for variant, rows in summary["variants_at_ablation_updates"].items():
        for seed, row in rows["seeds"].items():
            expected_folders[f"variants/{variant}/seed-{seed}"] = row
        equal(mean_of(list(rows["seeds"].values())), rows["mean"])
    assert {p.parent.relative_to(check).as_posix() for p in check.rglob("fit.json")} == set(
        expected_folders
    )
    largest = 0.0
    hashes = {}
    for folder, expected in expected_folders.items():
        root = check / folder
        meta = read(root / "fit.json")
        options = meta["options"]
        columns = options.get("columns", list(range(15)))
        model = TrajectoryModel(
            len(columns), meta["hidden_dim"], meta["updates"], meta["learning_rate"], meta["seed"]
        )
        model.net.load_state_dict(
            torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        )
        replay = score_gru(
            model, data, feats, columns, shuffled=options.get("shuffled", False), seed=meta["seed"]
        )
        with np.load(root / "predictions.npz") as z:
            assert set(z.files) == {str(c.conv_id) for c in data}, folder
            scores = {c.conv_id: z[str(c.conv_id)] for c in data}
        for c in data:
            saved = scores[c.conv_id]
            assert saved.shape == (len(c.turns),) and np.isfinite(saved).all(), folder
            assert ((saved >= 0) & (saved <= 1)).all(), folder
            diff = float(np.max(np.abs(replay[c.conv_id] - saved)))
            assert diff <= 1e-6, (folder, c.conv_id, diff)
            largest = max(largest, diff)
        metrics, _ = full_report(by, scores, lambda c, f: f, meta["threshold_target"])
        equal(metrics, read(root / "metrics.json"), folder)
        for split, values in metrics.items():
            assert values["calibration"]["fpr"] <= meta["threshold_target"] + 1e-12, (folder, split)
        computed = summarize(data, scores)
        equal(computed, read(root / "summary.json"), folder)
        equal(computed, expected, folder)
        for filename in ["model.pt", "predictions.npz", "fit.json", "metrics.json", "summary.json"]:
            file = root / filename
            hashes[file.relative_to(check).as_posix()] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()
        print(f"Verified weights, predictions and metrics: {folder}", flush=True)
    result = dict(
        model_fits=len(expected_folders),
        max_weight_replay_difference=largest,
        calibration_target=summary["target_fpr"],
        artifact_hashes=hashes,
        summary_sha256=hashlib.sha256((check / "summary.json").read_bytes()).hexdigest(),
    )
    dest = check / "verification.json"
    if dest.exists():
        equal(result, read(dest))
    else:
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"VERIFIED: {len(expected_folders)} fits; maximum replay difference {largest:.2e}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("outputs/investigation"))
    parser.add_argument("--check", type=Path, default=Path("outputs/training-length-verified"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    verify(args.run, args.check)


if __name__ == "__main__":
    main()
