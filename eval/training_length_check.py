"""GRU training-length check, refit from the saved investigation run.

The GRU is trained full-batch, so each configured "epoch" is a single optimizer
update. This script refits the synthetic-condition GRU from the saved frozen
emotion features with more updates and changes nothing else: same data, labels,
architecture, learning rate, seeds and threshold calibration. It also refits the
GRU ablations and the two investigation controls at a longer setting.

It reads outputs/investigation and writes a separate artifact set. Historical
runs are not modified. The 30-update refit is checked against the saved GRU
predictions, so the comparison starts from the exact reported model.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from data.schema import Conversation
from eval.evaluate import full_report
from experiments.artifacts import dump
from experiments.config import RunConfig
from experiments.training import fit_gru, score_gru

TEST_SPLITS = [
    "test",
    "test_heldout_pattern",
    "test_heldout_style",
    "test_heldout_both",
    "test_slow",
    "secondary_enron",
]
SUBSETS = {
    "no-delta": list(range(7)) + [14],
    "no-speaker": list(range(14)),
    "emotion-only": list(range(7)),
    "delta-speaker": list(range(7, 15)),
}


def max_auc(convs, scores):
    return float(roc_auc_score([c.label for c in convs], [scores[c.conv_id].max() for c in convs]))


def preask_auc(convs, scores):
    """Whole-pair AUC using only turns strictly before the scam's ask.

    Both twins are cut at the same index, so this asks whether the model's
    running score separates a scam from its twin at any point before the ask.
    Uses the known ask position, so it is an offline diagnostic only.
    """
    pairs = {}
    for c in convs:
        pairs.setdefault(c.pair_id, []).append(c)
    y, s = [], []
    for pair in pairs.values():
        ask = next(c for c in pair if c.label == 1).harmful_turn_idx
        for c in pair:
            y.append(c.label)
            s.append(float(scores[c.conv_id][:ask].max()))
    return float(roc_auc_score(y, s))


def summarize(data, scores, target=0.05):
    by = {s: [c for c in data if c.split == s] for s in sorted({c.split for c in data})}
    report, _ = full_report(by, scores, lambda c, f: f, target)
    # Real conversations also carry split "train" (mixed condition); the GRU
    # here is fit on synthetic training pairs only, so measure fit on those.
    synthetic_train = [c for c in by["train"] if c.generator != "human"]
    out = {
        "train_auc": max_auc(synthetic_train, scores),
        "test_preask_auc": preask_auc(by["test"], scores),
        "threshold": report["test"]["earliness"]["threshold"],
    }
    for split in TEST_SPLITS:
        r = report[split]
        out[split] = {
            "auc": r["classification"].get("auc"),
            "early_recall": r["earliness"]["early_recall"] if split != "secondary_enron" else None,
            "fpr": r["false_positives"]["fpr"],
        }
    return out


def mean_of(rows):
    """Average every numeric leaf across seeds (None stays None)."""
    first = rows[0]
    if isinstance(first, dict):
        return {k: mean_of([r[k] for r in rows]) for k in first}
    if first is None:
        return None
    return float(np.mean(rows))


def persist_fit(folder, model, data, feats, scores, metadata):
    """Save the fitted state and raw evidence before advancing to the next fit."""
    folder.mkdir(parents=True, exist_ok=False)
    torch.save(model.net.state_dict(), folder / "model.pt")
    np.savez_compressed(folder / "predictions.npz", **{str(k): v for k, v in scores.items()})
    by = {s: [c for c in data if c.split == s] for s in sorted({c.split for c in data})}
    metrics, _ = full_report(by, scores, lambda c, f: f, 0.05)
    dump(folder / "metrics.json", metrics)
    dump(folder / "fit.json", metadata)
    summary = summarize(data, scores)
    dump(folder / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("outputs/investigation"))
    p.add_argument("--out", type=Path, default=Path("outputs/training-length-verified"))
    p.add_argument("--updates", type=int, nargs="+", default=[30, 100, 300, 1000])
    p.add_argument("--ablation-updates", type=int, default=300)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Outputs are immutable; choose a fresh --out")
    if not (args.run / "COMPLETE").exists():
        raise ValueError("A completed investigation run is required")
    if any(u < 1 for u in args.updates) or args.ablation_updates < 1 or args.threads < 1:
        raise ValueError("Updates and threads must be positive")
    if len(set(args.updates)) != len(args.updates) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate updates/seeds would overwrite evidence")
    args.out.mkdir(parents=True)
    dump(args.out / "run_state.json", {"stage": "running", "arguments": vars(args) | {"run": str(args.run), "out": str(args.out)}})

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    config = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))["config"]
    # Older manifests predate these keys; the run used the RunConfig defaults,
    # which the reproduction check below confirms.
    lr = config.get("learning_rate", RunConfig.learning_rate)
    hidden = config.get("hidden_dim", RunConfig.hidden_dim)

    def fit_metadata(seed, updates, options=None):
        return dict(seed=seed, updates=updates, hidden_dim=hidden, learning_rate=lr,
                    options=options or {}, condition="synthetic", threshold_target=0.05)

    data = [Conversation(**c) for c in json.loads((args.run / "dataset.json").read_text("utf-8"))]
    with np.load(args.run / "frozen_emotion_features.npz") as z:
        feats = {c.conv_id: z[str(c.conv_id)] for c in data}
    train = [c for c in data if c.generator != "human" and c.split == "train"]

    def scored(model, cols=None, shuffled=False, seed=0):
        raw = score_gru(model, data, feats, cols, shuffled=shuffled, seed=seed)
        return {k: np.asarray(v) for k, v in raw.items()}

    # Reproduction check against the saved 30-epoch GRU.
    reproduction = {}
    for seed in args.seeds:
        model = fit_gru(train, feats, seed, config["epochs"], hidden_dim=hidden, lr=lr)
        new = scored(model)
        with np.load(args.run / "synthetic/gru" / f"seed-{seed}" / "predictions.npz") as old:
            diff = max(float(np.abs(new[c.conv_id] - old[str(c.conv_id)]).max()) for c in data)
        reproduction[str(seed)] = diff
        print(f"reproduction seed {seed}: max |diff| = {diff:.2e}", flush=True)
        # Float32 results differ slightly across machines and torch builds;
        # anything larger means this is not the reported model.
        if diff > 1e-4:
            raise ValueError(f"30-update refit does not reproduce saved seed {seed}")

    full_gru = {}
    for updates in args.updates:
        rows = {}
        for seed in args.seeds:
            model = fit_gru(train, feats, seed, updates, hidden_dim=hidden, lr=lr)
            scores = scored(model)
            rows[str(seed)] = persist_fit(args.out / "full" / f"updates-{updates}" / f"seed-{seed}",
                model, data, feats, scores, fit_metadata(seed, updates))
            print(f"full GRU, {updates} updates, seed {seed}", flush=True)
        full_gru[str(updates)] = dict(seeds=rows, mean=mean_of(list(rows.values())))

    variants = {name: dict(columns=cols) for name, cols in SUBSETS.items()}
    variants["preask-label"] = dict(early=True)
    variants["shuffled-prefix"] = dict(shuffled=True)
    long = {}
    for name, options in variants.items():
        rows = {}
        for seed in args.seeds:
            model = fit_gru(
                train, feats, seed, args.ablation_updates, hidden_dim=hidden, lr=lr, **options
            )
            scores = scored(
                model,
                options.get("columns"),
                shuffled=options.get("shuffled", False),
                seed=seed,
            )
            rows[str(seed)] = persist_fit(args.out / "variants" / name / f"seed-{seed}",
                model, data, feats, scores, fit_metadata(seed, args.ablation_updates, options))
            print(f"{name}, {args.ablation_updates} updates, seed {seed}", flush=True)
        long[name] = dict(seeds=rows, mean=mean_of(list(rows.values())))

    dump(
        args.out / "summary.json",
        dict(
            target_fpr=0.05,
            note=(
                "Full-batch training: one configured epoch is one optimizer update. "
                "Synthetic-condition GRU only; mixed-condition fits are not refit. "
                "Thresholds calibrated on synthetic legitimate validation twins, as in the run."
            ),
            reproduction_max_abs_diff=reproduction,
            full_gru=full_gru,
            ablation_updates=args.ablation_updates,
            variants_at_ablation_updates=long,
        ),
    )
    sources = [
        Path("eval/training_length_check.py"),
        Path("eval/evaluate.py"),
        Path("experiments/training.py"),
        Path("models/trajectory_model.py"),
        Path("data/labels.py"),
    ]
    inputs = [
        args.run / "dataset.json",
        args.run / "frozen_emotion_features.npz",
        args.run / "manifest.json",
    ] + sorted((args.run / "synthetic/gru").glob("seed-*/predictions.npz"))
    dump(
        args.out / "manifest.json",
        dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            python=platform.python_version(),
            torch=torch.__version__,
            seeds=args.seeds,
            updates=args.updates,
            ablation_updates=args.ablation_updates,
            learning_rate=lr,
            hidden_dim=hidden,
            input_hashes={f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},
            source_hashes={
                f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources
            },
        ),
    )
    (args.out / "requirements-lock.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )
    with zipfile.ZipFile(args.out / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(source, source.as_posix())
    dump(args.out / "run_state.json", {"stage": "completed", "model_fits": len(args.seeds) * (len(args.updates) + len(variants))})
    (args.out / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    print(f"COMPLETE: {args.out}")


if __name__ == "__main__":
    main()
