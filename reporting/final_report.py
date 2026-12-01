"""Generate the final report and its Markdown source from saved investigation evidence."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("outputs/investigation"))
    parser.add_argument("--audit", type=Path, default=Path("outputs/final-audit"))
    parser.add_argument(
        "--training-check", type=Path, default=Path("outputs/training-length-verified")
    )
    parser.add_argument("--out", type=Path, default=Path("output/pdf/FINAL_REPORT.pdf"))
    parser.add_argument("--markdown", type=Path, default=Path("FINAL_REPORT.md"))
    args = parser.parse_args()
    run = args.run
    audit = args.audit
    check_dir = args.training_check
    if not all((d / "COMPLETE").exists() for d in (run, audit, check_dir)):
        raise ValueError("Completed input runs required")
    verification = read(check_dir / "verification.json")
    if (
        verification["summary_sha256"]
        != hashlib.sha256((check_dir / "summary.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Training summary differs from verified evidence")
    for name, digest in verification["artifact_hashes"].items():
        if hashlib.sha256((check_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Verified training artifact changed: {name}")
    check = read(check_dir / "summary.json")
    long_updates = check["ablation_updates"]
    short_updates = min(check["full_gru"], key=int)
    gru_short = check["full_gru"][short_updates]["mean"]
    gru_long = check["full_gru"][str(long_updates)]["mean"]
    probes = read(audit / "prefix_probes.json")
    examples = read(audit / "paired_examples.json")
    cis = read(audit / "paired_uncertainty.json")["results"]
    perms = read(audit / "label_permutation_control.json")
    metrics = {}
    for p in run.glob("**/seed-*/metrics.json"):
        metrics.setdefault(p.parent.parent.relative_to(run).as_posix(), []).append(read(p))

    def val(name, split, section, key, target="0.05"):
        return mean(m[target][split][section][key] for m in metrics[name])

    def auc(name, split="test"):
        return f"{val(name,split,'classification','auc'):.3f}"

    def early(name, split="test"):
        return f"{val(name,split,'earliness','early_recall'):.1%}"

    def fpr(name, split="test"):
        return f"{val(name,split,'false_positives','fpr'):.1%}"

    standard = [r for r in examples if r["split"] == "test"]
    n = len(standard)
    phase_counts = Counter(c["phase"] for r in standard for c in r["changes"])
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(name="BodyR", fontName="Helvetica", fontSize=9.5, leading=12, spaceAfter=7)
    )
    styles.add(
        ParagraphStyle(
            name="SmallR", fontName="Helvetica", fontSize=8.2, leading=10.5, spaceAfter=5
        )
    )
    styles["Title"].fontSize = 19
    styles["Title"].leading = 23
    for key in ["Title", "Heading1", "Heading2"]:
        styles[key].textColor = colors.black
    story = []
    md = []

    def h(text, title=False):
        story.append(Paragraph(escape(text), styles["Title" if title else "Heading2"]))
        md.extend([("# " if title else "## ") + text, ""])

    def p(text, small=False):
        html = escape(text)
        url = "https://github.com/Sanshiv123/scam-trajectory-ml/tree/main"
        if url in html:
            html = html.replace(url, f'<link href="{url}" color="#245b87">{url}</link>')
        story.append(Paragraph(html, styles["SmallR" if small else "BodyR"]))
        md.extend([text, ""])

    def table(headers, rows, widths):
        cells = [
            [Paragraph(escape(str(c)), styles["SmallR"]) for c in row] for row in [headers] + rows
        ]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf0f3")),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b9c1c8")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.extend([t, Spacer(1, 8)])
        md.extend(
            ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        )
        md.extend("| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows)
        md.append("")

    def page():
        story.append(PageBreak())

    h("Emotional Trajectory Detection of Social Engineering", True)
    h("Final project report | December 1, 2026")
    p("Team 6: Rahul Ajith Kumar, Sanchusri Kavitha Babu, Sisvanthkumar Sathivadivel", True)
    p("Code and evidence: https://github.com/Sanshiv123/scam-trajectory-ml/tree/main", True)
    h("1. Question, scope and conclusion")
    p(
        "Can a model of turn-by-turn emotion provide earlier warning of a harmful request than isolated-message or aggregate scorers, at a comparable false-alarm cost? We investigated this on controlled business-email-compromise and vishing-style templates, then tested timing and domain shifts."
    )
    p(
        f'The revised emotion GRU achieves standard-test AUC {auc("synthetic/gru")} and early recall {early("synthetic/gru")} at a target 5% operating point; observed test FPR is {fpr("synthetic/gru")}. This setup does not demonstrate useful early warning. The final audit finds exploitable pre-ask information, largely localized to a deliberately class-specific authority/verification template contrast. It cannot establish that this information generalizes beyond template wording.'
    )
    p(
        f"A training-length check (section 5) documents low training-conversation AUC in the original configuration: with {short_updates} full-batch updates it reaches only {gru_short['train_auc']:.3f} AUC on its own training data. With {long_updates} updates and the same data, architecture and optimizer settings, its standard-test AUC rises to {gru_long['test']['auc']:.3f}, yet early recall stays at {gru_long['test']['early_recall']:.1%} and unseen-pattern AUC falls to {gru_long['test_heldout_pattern']['auc']:.3f}. Longer training improves whole-conversation ranking without materially rescuing early recall in these tested settings. This comparison does not isolate why early warning remains weak; supervision, feature limitations and template design remain plausible contributors."
    )
    h("2. From the MVP to the investigation")
    p(
        "The original MVP implemented position, message, running-aggregate and GRU scorers. MVP feedback exposed validation-threshold errors, a need to investigate pre-ask labels, and overstatement of a template-style holdout as an LLM holdout. We corrected threshold ties and off-by-one behavior, removed final-length leakage, grouped the opening probe correctly, and reran the original data separately."
    )
    p(
        "The revised benchmark has 744 synthetic conversations: 240 training, 120 calibration validation, 120 standard test, three 48-conversation held-out tests, and 120 delayed-ask examples. Matched twins share their opening, speaker schedule, length and scenario variables. Delayed variants reuse standard-test scenarios only. Another 410 real presumed-legitimate conversations enter mixed training, 73 are diagnostic validation, and 200 Enron conversations are independent FPR checks."
    )
    p(
        "Neural fits use seeds 0, 1 and 2, 30 fixed epochs and a one-layer 64-unit GRU. Training is full-batch, so each epoch is a single optimizer update; section 5 tests whether 30 updates is enough. Frozen emotion distributions (7), deltas (7), and speaker flag (1) are contrasted with isolated-message, aggregate, TF-IDF and frozen DistilBERT references. Deterministic linear models run once. Thresholds use synthetic legitimate validation twins only; neither held-out labels nor real-Enron test outcomes enter fitting or calibration."
    )
    h("3. Core results: target 5% FPR")
    table(
        ["Scorer", "Standard AUC", "Early recall", "Actual test FPR"],
        [
            [name, auc(key), early(key), fpr(key)]
            for name, key in [
                ("Position", "synthetic/position"),
                ("Message", "synthetic/message"),
                ("Aggregate", "synthetic/aggregate"),
                ("GRU", "synthetic/gru"),
            ]
        ],
        [110, 100, 100, 160],
    )
    p(
        "AUC measures whole-conversation ranking, not early alerts. A correct empirical validation threshold does not guarantee test FPR. Full 1%/5%/10% operating-point results, actual FPRs and Wilson intervals remain in the saved metrics.",
        True,
    )
    page()

    h("4. What failed and what the controls taught us")
    table(
        ["GRU evaluation split", "AUC", "Early recall", "Actual FPR"],
        [
            [label, auc("synthetic/gru", s), early("synthetic/gru", s), fpr("synthetic/gru", s)]
            for label, s in [
                ("Unseen pattern", "test_heldout_pattern"),
                ("Unseen style", "test_heldout_style"),
                ("Both held out", "test_heldout_both"),
                ("Delayed ask", "test_slow"),
            ]
        ],
        [170, 80, 100, 120],
    )
    p(
        "The delayed-ask early-recall increase is accompanied by an even larger legitimate-twin false-alarm rate. We therefore treat it as failure to transfer calibration/timing, not successful robustness. These conversations add neutral setup and delay the ask; they are not validated subtle or adaptive evasion."
    )
    p(
        f"The timing result also changes with additional optimization; this does not establish why it changes. With {long_updates} updates (section 5) the delayed-ask false-alarm rate falls to {gru_long['test_slow']['fpr']:.1%} and early recall to {gru_long['test_slow']['early_recall']:.1%}, so the longer-trained GRU still gives no useful early warning there. The same longer training does not help on unseen scam patterns: AUC {gru_long['test_heldout_pattern']['auc']:.3f} for the unseen pattern and {gru_long['test_heldout_both']['auc']:.3f} with both pattern and style held out."
    )
    table(
        ["Training / control", "Standard AUC", "Early recall"],
        [
            [label, auc(key), early(key)]
            for label, key in [
                ("Full GRU", "synthetic/gru"),
                ("No delta", "ablation/no-delta"),
                ("No speaker", "ablation/no-speaker"),
                ("Emotion only", "ablation/emotion-only"),
                ("Delta + speaker", "ablation/delta-speaker"),
                ("Shuffled observed history", "investigation/shuffled-prefix"),
                ("Soft pre-ask training labels", "investigation/preask-label"),
            ]
        ],
        [250, 100, 120],
    )
    p(
        "The observed-history shuffle control keeps the current turn fixed, permutes only observed history, and recomputes deltas. Small AUC differences do not establish a practically useful ordering advantage. The softer urgency/authority training labels did not rescue standard-test early recall. The GRU rows use 30 full-batch updates, where training-conversation AUC is low. Interpret these comparisons as conditional on that configuration. Section 5 refits all of them with longer training."
    )
    p(
        "Paired bootstrap differences from the checkpoint are conditional on seed-0 fits and fixed thresholds. They are not confidence statements about deployment performance, unseen template families, or all training uncertainty. Multi-seed results are reported separately."
    )
    h("Real-text and shortcut checks")
    table(
        ["Scorer", "Enron FPR, synthetic train", "Enron FPR, mixed train"],
        [
            [
                label,
                fpr("synthetic/" + key, "secondary_enron"),
                fpr("mixed/" + key, "secondary_enron"),
            ]
            for label, key in [
                ("Position", "position"),
                ("Aggregate", "aggregate"),
                ("GRU", "gru"),
                ("Frozen DistilBERT prefix", "distilbert-frozen-prefix"),
            ]
        ],
        [180, 145, 145],
    )
    p(
        "The prior draft incorrectly described a large position-only Enron FPR spike; the saved rebuilt results show 0.0%, and that historical claim is excluded here. Low FPR on presumed-legitimate text does not establish recall on real scams. The full-transcript style probe reaches AUC 1.000, a warning that high template classification scores need not reflect generalizable manipulation detection."
    )
    page()

    h("5. Training length, early warning and supervision")
    p(
        f"The GRU is trained full-batch, so the {short_updates} configured epochs are {short_updates} optimizer updates. To test whether that is enough, we refit the synthetic-condition GRU from the saved frozen emotion features at four update counts, holding data, labels, architecture, learning rate, seeds and validation-only calibration fixed. Runtime versions are recorded in the new manifest; numerical reproduction is checked explicitly. The {short_updates}-update refits reproduce the saved predictions (largest per-turn difference {max(check['reproduction_max_abs_diff'].values()):.1e}) within float32 tolerance. The full GRU is fit at four update counts; six additional variants are fit at 300 updates. Across three seeds, all 30 new fits retain weights, per-turn predictions and full metrics; independent replay verifies the weights reproduce predictions and that predictions reproduce the report."
    )
    table(
        [
            "Updates",
            "Train AUC",
            "Standard AUC",
            "Pre-ask AUC",
            "Early recall",
            "Test FPR",
            "Unseen-pattern AUC",
            "Enron FPR",
        ],
        [
            [
                u,
                f"{m['train_auc']:.3f}",
                f"{m['test']['auc']:.3f}",
                f"{m['test_preask_auc']:.3f}",
                f"{m['test']['early_recall']:.1%}",
                f"{m['test']['fpr']:.1%}",
                f"{m['test_heldout_pattern']['auc']:.3f}",
                f"{m['secondary_enron']['fpr']:.1%}",
            ]
            for u, m in sorted(
                ((u, v["mean"]) for u, v in check["full_gru"].items()), key=lambda x: int(x[0])
            )
        ],
        [50, 55, 62, 58, 58, 52, 75, 55],
    )
    p(
        "Means over seeds 0, 1 and 2 at the 5% target. Train AUC is on the 240 synthetic training conversations. Pre-ask AUC scores each scam and its twin using only turns before the scam's ask; it uses the known ask position, so it is an offline diagnostic.",
        True,
    )
    p(
        f"At {short_updates} updates the GRU has low training-conversation AUC, which makes its near-chance standard-test AUC insufficient evidence about the value of emotion trajectories. Longer training raises whole-conversation AUC, but the pre-ask AUC stays at or below 0.5 and early recall stays near zero. The extra fit does not carry over to the unseen scam pattern, and false alarms on real Enron email rise. These exploratory comparisons support better whole-transcript ranking on familiar templates, without demonstrating useful early warning or transfer to unseen patterns. The tested update counts were inspected on existing tests; they are not a validation-selected operating model or a fresh confirmatory result."
    )
    table(
        ["GRU variant", "Standard AUC", "Early recall", "Test FPR", "Pre-ask AUC"],
        [
            [
                label,
                f"{m['test']['auc']:.3f}",
                f"{m['test']['early_recall']:.1%}",
                f"{m['test']['fpr']:.1%}",
                f"{m['test_preask_auc']:.3f}",
            ]
            for label, m in [("Full GRU", gru_long)]
            + [
                (label, check["variants_at_ablation_updates"][key]["mean"])
                for label, key in [
                    ("No delta", "no-delta"),
                    ("No speaker", "no-speaker"),
                    ("Emotion only", "emotion-only"),
                    ("Delta + speaker", "delta-speaker"),
                    ("Shuffled observed history", "shuffled-prefix"),
                    ("Soft pre-ask training labels", "preask-label"),
                ]
            ]
        ],
        [170, 75, 75, 70, 80],
    )
    p(
        f"All variants refit with {long_updates} updates, seeds 0, 1 and 2. Removing feature groups, shuffling observed history or softening pre-ask labels gives standard AUC between {min(v['mean']['test']['auc'] for v in check['variants_at_ablation_updates'].values()):.3f} and {max(v['mean']['test']['auc'] for v in check['variants_at_ablation_updates'].values()):.3f}, against {gru_long['test']['auc']:.3f} for the full GRU, and no variant exceeds {max(v['mean']['test']['early_recall'] for v in check['variants_at_ablation_updates'].values()):.1%} early recall. These seed means are descriptive comparisons, without paired uncertainty for the differences; they do not establish a causal benefit of turn order or deltas. No tested variant demonstrates useful early warning. The shuffled-history control trains on one label per shuffled prefix, so its training differs from the full GRU in more than turn order.",
        True,
    )
    p(
        "Three benchmark properties motivate possible explanations; this study does not causally isolate them. First, the training labels mark every turn before the ask as legitimate, for scams and twins alike, which discourages pre-ask alerts but does not mathematically force zero early recall. The soft-label variant only relaxes this for urgency and authority turns. Second, before the ask a scam and its twin use different class-specific phrase banks at the authority turn two turns before the ask. Whether these contrasts convey independently valid warning information remains unverified. The urgency turns come from the same phrase bank for both classes, and other pre-ask turns are identical within each pair; urgency wording can differ because the shared bank is sampled independently. Third, every turn after the ask is word-for-word identical in the scam and its twin but labeled scam in one and legitimate in the other."
    )
    p(
        f"The third property matters most for scorers that see one turn at a time. They receive identical text with opposite labels, which cannot be distinguished by isolated text alone. This ambiguity could contribute to weak isolated-message performance; we have not established the cause of its below-chance ranking (standard AUC {auc('synthetic/message')}). A useful next design would separately annotate observable warning cues and eventual scam outcomes, and would give scams and twins pre-ask turns that differ in validated, independently written ways."
    )
    page()

    h("6. Following the November 16 feedback")
    p(
        "The instructor asked whether meaningful early warning signs are present: compare missed scams with legitimate twins before the request, and check whether differences go beyond template wording. The earlier automated diff answered only whether strings differed. We correct its semantic overclaim and add controlled prefix diagnostics."
    )
    p(
        f'The new audit records all {len(examples)} paired test scenarios, their exact differing pre-ask turns and stored GRU alerts for all three seeds. On the standard test, all {n} scams are missed early at the target 5% point in every seed. All {n} pairs differ at authority turns; {phase_counts["urgency"]} also differ at urgency turns. These are lexical/provenance counts, not independently validated semantic judgments.'
    )
    p(
        "Generator inspection explains the contrast: scam authority turns and twin verification turns come from different class-specific banks by design. Urgency turns for both classes come from the same bank, drawn independently. Thus different urgency strings can express the same business pressure; unequal text is not automatically different intent."
    )
    h("Offline pre-ask probe experiment")
    p(
        "For each matched pair, cut both transcripts strictly before the annotated ask. Fit only on training-pair snapshots, and evaluate the existing test splits. Fit TF-IDF logistic and surface-style logistic probes on: original prefixes, authority-removed prefixes, urgency-removed prefixes, and identical first-two-turn openings. The known ask cutoff makes these offline diagnostics, not deployable early-recall measurements. This is exploratory reuse of existing tests, not fresh confirmatory evaluation."
    )
    table(
        ["Pre-ask input", "Style AUC", "TF-IDF AUC", "TF-IDF paired 95% interval"],
        [
            [
                label,
                f"{probes[key+'/style']['test']['auc']:.3f}",
                f"{probes[key+'/tfidf']['test']['auc']:.3f}",
                f"[{cis[key+'/tfidf']['ci95'][0]:.3f}, {cis[key+'/tfidf']['ci95'][1]:.3f}]",
            ]
            for label, key in [
                ("Original", "original"),
                ("Authority removed", "authority_removed"),
                ("Urgency removed", "urgency_removed"),
                ("Opening only", "opening_only"),
            ]
        ],
        [140, 80, 80, 170],
    )
    p(
        "Intervals use 1,000 matched-pair resamples, conditional on the fitted probes. Shared template families and fitting uncertainty are not covered, so these are descriptive intervals, not real-world population guarantees."
    )
    p(
        "Removing authority turns sharply reduces separability; removing urgency does not. But authority removal removes semantics and stylistic fingerprints together. The control localizes class information to a template contrast; it cannot identify how much is genuine warning content versus wording. The pre-ask style AUC is distinct from the earlier whole-transcript style AUC."
    )
    p(
        f'As a negative control, 100 within-pair training-label shuffles give standard-test TF-IDF AUC mean {mean(x["auc"] for x in perms):.3f}, range [{min(x["auc"] for x in perms):.3f}, {max(x["auc"] for x in perms):.3f}]. The wide range is consistent with sensitivity to a small shared wording bank. This is a descriptive control, not a formal permutation significance test.'
    )
    page()

    h("7. Reading actual paired errors")
    p(
        "The following is an AI-assisted analyst reading of saved examples, not a blind human realism audit, independent intent annotation, or team-rater agreement study. Labels remain generator-assigned. Exact paired texts and every seed's score/threshold are saved for review."
    )

    def example(predicate):
        for row in standard:
            for change in row["changes"]:
                if predicate(row, change):
                    return row, change
        raise ValueError("Example missing")

    selections = [
        (
            lambda r, c: c["phase"] == "authority"
            and "without a separate confirmation call" in c["scam"],
            "Explicit bypass cue",
            "The scam-side text requests avoiding a confirmation call; the twin asks for standard verification. This is a plausible security-relevant content contrast. However, it is generated by class-specific banks and has not been shown to survive independently written paraphrases or legitimate exceptions.",
        ),
        (
            lambda r, c: c["phase"] == "authority" and "keep it contained" in c["scam"],
            "Secrecy with ambiguous context",
            "Discouraging oversight contrasts with a countersign/normal-process request. Confidential acquisitions can also be legitimate, so secrecy alone does not establish malicious intent. The transcript lacks independent identity/authorization evidence.",
        ),
        (
            lambda r, c: c["phase"] == "authority" and "separate ticket" in c["scam"],
            "Workflow shortcut with ambiguous context",
            "Avoiding a new ticket may indicate process bypass, but can also be ordinary IT workflow. The generator supplies the scam label; a human cannot establish intent solely from this phrase.",
        ),
        (
            lambda r, c: c["phase"] == "urgency",
            "Wording difference without established intent difference",
            "Both sides express deadline pressure. These lines come from the same urgency bank. Counting their inequality as proof of manipulation would overstate the evidence.",
        ),
    ]
    for predicate, title, interpretation in selections:
        row, c = example(predicate)
        h(f'{title} | conversation {row["id"]}, turn {c["turn"]}')
        p("Scam-side: " + c["scam"], True)
        p("Legitimate twin: " + c["twin"], True)
        p(interpretation)
    h("What this answers, and what it leaves open")
    p(
        "The audit establishes that pre-ask differences exist and are learnable in this benchmark, especially in authority/verification turns. Some examples plausibly change a requested process; others are ambiguous. It does not establish that every missed case contains independently meaningful warning signs or that a detector would generalize beyond templates. A blinded paraphrase/intent review remains necessary to answer that part of the instructor's question."
    )
    page()

    h("8. Learning, limitations and next steps")
    p(
        "Calibration corrections, paired controls and delayed-ask failures changed how we interpreted the model. Prefix diagnostics localized information without establishing semantic validity. The training sweep shows why a weakly fit baseline cannot support a broad negative claim about emotion trajectories. Our rerun exactly reproduces the original 30-update predictions, but longer fits differ numerically from the earlier summary-only run. We report the new saved fits, without pooling runs or attributing differences to a proven cause; identical seeds do not guarantee identical long-training results across runtimes."
    )
    p(
        "Longer training improves standard-template whole-transcript AUC in this exploratory sweep. Useful early warning, real-LLM generalization and real-world scam detection remain unestablished. Frozen DistilBERT uses token-mean embeddings and a logistic classifier; its prefix version averages observed turn embeddings. It is not a fine-tuned transcript model. Raw text itself is not a content-free style feature, and a high text AUC alone does not prove a shortcut."
    )
    p(
        "The dataset is a small controlled template benchmark, with no independent real-scam test and no completed human realism audit. Provided Enron/ESConv/AnnoMI negatives are presumed legitimate; original threading and labels were not independently verified. Exact deduplication cannot exclude related threads or semantic duplicates. The same test sets were reused for exploratory diagnosis, and pair-level intervals do not account for dependence among shared template families."
    )
    p(
        "The next scientific iteration should first have reviewers independently judge whether paired pre-ask texts differ in process/authorization, only style, both, or are indeterminate. Include same-intent paraphrases and legitimate confidentiality/urgent-work exceptions. Keep raters blind to generator labels, preserve disagreements, and verify ask positions. Then test a frozen detector on new scenario/wording families. Calibrate any length-matched threshold using validation examples only and retain fresh delayed-ask tests."
    )
    h("9. Reproduction and evidence")
    p(
        "Historical model artifacts are preserved in outputs/corrected-mvp and outputs/investigation. Their saved source snapshots, model revisions, weights, dependency locks and per-turn predictions identify the experiments actually completed. The new audit is a separate artifact set under outputs/final-audit; it does not alter historical model outcomes."
    )
    table(
        ["Command", "Purpose"],
        [
            ["python -m unittest discover -s tests -v", "Integrity and regression tests"],
            [
                "python -m eval.verify_outputs outputs/corrected-mvp outputs/investigation",
                "Recompute historical metrics",
            ],
            [
                "python -m eval.final_audit --out outputs/NEW-AUDIT",
                "New paired-prefix diagnostics; existing directories protected",
            ],
            [
                "python -m eval.audit_uncertainty --audit outputs/NEW-AUDIT",
                "Bootstrap the new saved probe predictions",
            ],
            [
                "python -m eval.training_length_check --out outputs/NEW-CHECK",
                "Refit and save weights, predictions and metrics for all 30 fits",
            ],
            [
                "python -m eval.verify_training_length_check",
                "Reload all weights; replay predictions and recompute metrics",
            ],
            [
                "python -m reporting.final_report",
                "Generate FINAL_REPORT.md and final PDF from saved evidence",
            ],
        ],
        [295, 175],
    )
    p(
        "Audit files: paired_examples.json (paired text, phase and model outcomes), prefix_probes.json (every diagnostic prediction), label_permutation_control.json (100 shuffled-label controls), paired_uncertainty.json, and manifest.json (input/source hashes). Verified training-length evidence: outputs/training-length-verified/ contains per-fit model.pt, predictions.npz, metrics.json and fit.json, plus aggregate summary.json, source.zip, runtime lock, input/source hashes and verification.json. Sisvanth's earlier summary-only outputs/training-length-check/ remains preserved separately. Reporting is reproducible and separate from training. The recorded demo is a separate submission artifact, to be prepared after this work.",
        True,
    )
    p(
        "Pretrained models used in the existing runs: j-hartmann/emotion-english-distilroberta-base and distilbert/distilbert-base-uncased. Exact revisions and token limits are recorded in outputs/investigation/manifest.json. The run source archives and repository history provide the methodological provenance; no unsupported historical performance figures are reused.",
        True,
    )

    page()
    h("Appendix: research context and implementation")
    h("Related work")
    p(
        "CAPE (Brabec et al., 2023) combines independent detectors across email text, images, metadata and communication context for BEC detection. Dorr et al. (2020) use linguistic and structural cues to identify asks and framing in social-engineering messages. Lumen (Shi et al., 2021) models six influence cues in text, including emotion and framing. These motivate our comparison, but we did not evaluate their systems on this benchmark."
    )
    p(
        "Vishing-Tactics-Bench (Lee et al., 2026) studies turn-by-turn harm forecasting using 35,340 labeled scammer utterances across 5,645 synthetic Chinese calls. Its task and evaluation differ from our paired-template early-warning study. We make no exhaustive novelty claim, no claim that our masks isolate semantics from style, and no comparative performance claim against these papers."
    )
    p(
        "References: Brabec et al., A Modular and Adaptive System for Business Email Compromise Detection (2023), https://arxiv.org/abs/2308.10776. Dorr et al., Detecting Asks in SE attacks: Impact of Linguistic and Structural Knowledge (2020), https://arxiv.org/abs/2002.10931. Shi et al., Lumen: A Machine Learning Framework to Expose Influence Cues in Text (2021), https://arxiv.org/abs/2107.10655. Lee et al., Vishing-Tactics-Bench: Forecasting Exploitation Trajectories in Voice Phishing Calls (2026), https://arxiv.org/abs/2609.07151.",
        True,
    )
    h("System design")
    p(
        "data/ assembles synthetic pairs and provided real-negative snapshots. features/ caches frozen emotion and text representations. models/ contains position and message logistic scorers, the aggregate transform, the GRU and text references. experiments/ selects train/calibration/test pools and stores completed fits. eval/ computes metrics and replays saved evidence; reporting/ generates this PDF and matching Markdown from those artifacts."
    )
    p(
        "The models receive different context. Position uses observed turn index. Isolated-message logistic regression uses the seven emotion values and speaker flag, excluding deltas. The aggregate averages the running mean and running maximum of message scores. The one-layer 64-unit GRU receives emotion, previous-turn deltas and speaker. It uses Adam with learning rate 0.01. Original neural fits use seeds 0, 1 and 2; deterministic linear baselines run once. The longer sweep changes update counts and explicitly named variants, not the frozen feature encoder."
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(45, 26, "Team 6 | Final investigation | December 1, 2026")
        canvas.drawRightString(565, 26, str(doc.page))

    SimpleDocTemplate(
        str(args.out),
        pagesize=letter,
        leftMargin=46,
        rightMargin=46,
        topMargin=38,
        bottomMargin=40,
        title="Emotional Trajectory Detection: Final Investigation",
        author="Team 6",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    args.markdown.write_bytes("\n".join(md).encode("utf-8"))
    sources = [
        Path("reporting/final_report.py"),
        audit / "manifest.json",
        audit / "prefix_probes.json",
        audit / "paired_uncertainty.json",
        audit / "paired_examples.json",
        audit / "label_permutation_control.json",
        check_dir / "summary.json",
        check_dir / "manifest.json",
        check_dir / "verification.json",
    ]
    provenance = {
        "inputs": {f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        "pdf_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "markdown_sha256": hashlib.sha256(args.markdown.read_bytes()).hexdigest(),
    }
    args.out.with_suffix(".provenance.json").write_bytes(
        json.dumps(provenance, indent=2).encode("utf-8")
    )
    print(args.out.resolve())


if __name__ == "__main__":
    main()
