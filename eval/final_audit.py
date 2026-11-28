"""Offline matched-prefix investigation. No semantic labels are inferred from string differences.

Prefix cutoffs use known ask annotations, so probe AUCs are offline diagnostics,
not deployable early-recall estimates. All probe fitting uses training pairs only.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.schema import Conversation
from experiments.probes import style_vector


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prefix_pair(scam, twin, mask=None):
    ask = scam["harmful_turn_idx"]
    if scam["pair_id"] != twin["pair_id"] or scam["split"] != twin["split"]:
        raise ValueError("Pair crosses identity/split")
    if scam["label"] != 1 or twin["label"] != 0:
        raise ValueError("Pair needs one scam and one legitimate twin")
    if len(scam["turns"]) != len(twin["turns"]) or scam["phases"] != twin["phases"]:
        raise ValueError("Mismatched schedule")
    indices = [i for i in range(ask) if scam["phases"][i] != mask]
    if mask == "opening-only":
        indices = list(range(min(2, ask)))
    return [
        dict(
            c, turns=[c["turns"][i] for i in indices], speakers=[c["speakers"][i] for i in indices]
        )
        for c in (scam, twin)
    ]


def pairing(data):
    groups = {}
    for c in data:
        if c["generator"] != "human":
            groups.setdefault(c["pair_id"], []).append(c)
    pairs = []
    for pair in groups.values():
        if len(pair) != 2:
            raise ValueError("Expected exactly two matched examples")
        scam, twin = sorted(pair, key=lambda c: c["label"], reverse=True)
        prefix_pair(scam, twin)
        pairs.append((scam, twin))
    return pairs


def fit_probe(train, kind, shuffled_seed=None):
    if not train or any(c["split"] != "train" for c in train):
        raise ValueError("Probe fitting is restricted to training examples")
    y = np.array([c["label"] for c in train])
    if shuffled_seed is not None:
        rng = np.random.default_rng(shuffled_seed)
        for start in range(0, len(y), 2):
            if rng.random() < 0.5:
                y[start : start + 2] = y[start : start + 2][::-1]
    if kind == "style":
        x = [style_vector(Conversation(**c)) for c in train]
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        )
        model.fit(x, y)
    else:
        x = [" ".join(c["turns"]) for c in train]
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=6000),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )
        model.fit(x, y)
    return model


def predict(model, data, kind):
    x = (
        [style_vector(Conversation(**c)) for c in data]
        if kind == "style"
        else [" ".join(c["turns"]) for c in data]
    )
    return model.predict_proba(x)[:, 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("outputs/investigation"))
    p.add_argument("--out", type=Path, default=Path("outputs/final-audit"))
    p.add_argument("--permutations", type=int, default=100)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Audit outputs are immutable; choose a fresh --out")
    data = read(args.run / "dataset.json")
    pairs = pairing(data)
    rows = []
    for scam, twin in pairs:
        if not scam["split"].startswith("test"):
            continue
        ask = scam["harmful_turn_idx"]
        changes = [
            dict(
                turn=i,
                phase=scam["phases"][i],
                scam=scam["turns"][i],
                twin=twin["turns"][i],
                provenance=(
                    "class_specific_authority_vs_verify_banks"
                    if scam["phases"][i] == "authority"
                    else "same_urgency_bank_independent_draws"
                ),
            )
            for i in range(ask)
            if scam["turns"][i] != twin["turns"][i]
        ]
        rows.append(
            dict(
                id=scam["conv_id"],
                pair_id=scam["pair_id"],
                split=scam["split"],
                pattern=scam["pattern"],
                style=scam["generator"],
                ask=ask,
                changes=changes,
                semantic_review="Not independently human-validated",
            )
        )
    seed_summary = {}
    for seed in (0, 1, 2):
        folder = args.run / "synthetic/gru" / f"seed-{seed}"
        metrics = read(folder / "metrics.json")["0.05"]
        with np.load(folder / "predictions.npz") as predictions:
            for row in rows:
                values = predictions[str(row["id"])]
                ask = row["ask"]
                threshold = metrics[row["split"]]["earliness"]["threshold"]
                crosses = np.flatnonzero(values >= threshold)
                alert = int(crosses[0]) if len(crosses) else None
                row.setdefault("gru", {})[str(seed)] = dict(
                    first_alert=alert,
                    early=alert is not None and alert < ask,
                    threshold=threshold,
                    preask_max=float(values[:ask].max()),
                )
        seed_summary[str(seed)] = {
            split: dict(
                n_scams=sum(r["split"] == split for r in rows),
                early=sum(r["gru"][str(seed)]["early"] for r in rows if r["split"] == split),
            )
            for split in sorted({r["split"] for r in rows})
        }
    probe_results = {}
    for condition, mask in [
        ("original", None),
        ("authority_removed", "authority"),
        ("urgency_removed", "urgency"),
        ("opening_only", "opening-only"),
    ]:
        snapshots = [c for pair in pairs for c in prefix_pair(*pair, mask=mask)]
        train = [c for c in snapshots if c["split"] == "train"]
        tests = {
            s: [c for c in snapshots if c["split"] == s] for s in sorted({r["split"] for r in rows})
        }
        for kind in ("style", "tfidf"):
            model = fit_probe(train, kind)
            result = {}
            for split, test in tests.items():
                scores = predict(model, test, kind)
                result[split] = dict(
                    n=len(test),
                    auc=float(roc_auc_score([c["label"] for c in test], scores)),
                    predictions=[
                        dict(id=c["conv_id"], pair=c["pair_id"], label=c["label"], score=float(s))
                        for c, s in zip(test, scores)
                    ],
                )
            probe_results[f"{condition}/{kind}"] = result
    train = [c for pair in pairs for c in prefix_pair(*pair) if c["split"] == "train"]
    test = [c for pair in pairs for c in prefix_pair(*pair) if c["split"] == "test"]
    permutation = []
    for seed in range(args.permutations):
        model = fit_probe(train, "tfidf", shuffled_seed=seed)
        scores = predict(model, test, "tfidf")
        permutation.append(
            dict(
                seed=seed,
                auc=float(roc_auc_score([c["label"] for c in test], scores)),
                scores=scores.tolist(),
            )
        )
    args.out.mkdir(parents=True)

    def save(name, value):
        (args.out / name).write_text(json.dumps(value, indent=2), encoding="utf-8")

    save("paired_examples.json", rows)
    save("gru_by_seed.json", seed_summary)
    save("prefix_probes.json", probe_results)
    save("label_permutation_control.json", permutation)
    inputs = [args.run / "dataset.json", args.run / "error_inventory.json"]
    inputs += list((args.run / "synthetic/gru").glob("seed-*/predictions.npz"))
    inputs += list((args.run / "synthetic/gru").glob("seed-*/metrics.json"))
    sources = [
        Path("eval/final_audit.py"),
        Path("data/investigation_data.py"),
        Path("experiments/probes.py"),
    ]
    save(
        "manifest.json",
        dict(
            git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            python=platform.python_version(),
            input_hashes={f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},
            source_hashes={
                f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources
            },
            method="Offline oracle-cutoff prefix snapshots; fit on train only; masks remove content AND style together",
            human_annotation_completed=False,
            independent_paraphrase_validation_completed=False,
            permutation_note=f"{args.permutations} training-label shuffles, descriptive negative control, not a significance test",
        ),
    )
    (args.out / "requirements-lock.txt").write_text(
        subprocess.check_output([__import__("sys").executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )
    (args.out / "COMPLETE").write_text(
        "Audit completed; semantic validation remains uncompleted.\n"
    )
    print(
        json.dumps(
            {
                key: {s: round(r["auc"], 3) for s, r in value.items()}
                for key, value in probe_results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
