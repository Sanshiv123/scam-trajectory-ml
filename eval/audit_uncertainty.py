"""Descriptive matched-pair bootstrap of fixed offline probe predictions."""

import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=Path("outputs/final-audit"))
    root = parser.parse_args().audit
    probes = json.loads((root / "prefix_probes.json").read_text())
    result = {}
    for kind in ("style", "tfidf"):
        rows = probes[f"original/{kind}"]["test"]["predictions"]
        y = np.array([r["label"] for r in rows])
        base = np.array([r["score"] for r in rows])
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(r["pair"], []).append(i)
        blocks = list(groups.values())
        for condition in ("original", "authority_removed", "urgency_removed", "opening_only"):
            other = probes[f"{condition}/{kind}"]["test"]["predictions"]
            assert [r["id"] for r in rows] == [r["id"] for r in other]
            scores = np.array([r["score"] for r in other])
            rng = np.random.default_rng(2026)
            aucs = []
            deltas = []
            for _ in range(1000):
                idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
                a = roc_auc_score(y[idx], scores[idx])
                aucs.append(a)
                deltas.append(a - roc_auc_score(y[idx], base[idx]))
            result[f"{condition}/{kind}"] = dict(
                auc=float(roc_auc_score(y, scores)),
                ci95=np.quantile(aucs, [0.025, 0.975]).tolist(),
                delta_ci95=np.quantile(deltas, [0.025, 0.975]).tolist(),
            )
    artifact = dict(
        method="1000 matched-pair resamples; fixed fitted models; descriptive only. Shared template families and training uncertainty are not covered.",
        results=result,
    )
    out = root / "paired_uncertainty.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
