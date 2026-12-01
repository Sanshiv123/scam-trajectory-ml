# Emotional Trajectory Detection of Social Engineering

## Final project report | December 1, 2026

Team 6: Rahul Ajith Kumar, Sanchusri Kavitha Babu, Sisvanthkumar Sathivadivel

Code and evidence: https://github.com/Sanshiv123/scam-trajectory-ml/tree/main

## 1. Question, scope and conclusion

Can a model of turn-by-turn emotion provide earlier warning of a harmful request than isolated-message or aggregate scorers, at a comparable false-alarm cost? We investigated this on controlled business-email-compromise and vishing-style templates, then tested timing and domain shifts.

The revised emotion GRU achieves standard-test AUC 0.557 and early recall 0.0% at a target 5% operating point; observed test FPR is 8.9%. This setup does not demonstrate useful early warning. The final audit finds exploitable pre-ask information, largely localized to a deliberately class-specific authority/verification template contrast. It cannot establish that this information generalizes beyond template wording.

A training-length check (section 5) documents low training-conversation AUC in the original configuration: with 30 full-batch updates it reaches only 0.536 AUC on its own training data. With 300 updates and the same data, architecture and optimizer settings, its standard-test AUC rises to 0.762, yet early recall stays at 1.7% and unseen-pattern AUC falls to 0.394. Longer training improves whole-conversation ranking without materially rescuing early recall in these tested settings. This comparison does not isolate why early warning remains weak; supervision, feature limitations and template design remain plausible contributors.

## 2. From the MVP to the investigation

The original MVP implemented position, message, running-aggregate and GRU scorers. MVP feedback exposed validation-threshold errors, a need to investigate pre-ask labels, and overstatement of a template-style holdout as an LLM holdout. We corrected threshold ties and off-by-one behavior, removed final-length leakage, grouped the opening probe correctly, and reran the original data separately.

The revised benchmark has 744 synthetic conversations: 240 training, 120 calibration validation, 120 standard test, three 48-conversation held-out tests, and 120 delayed-ask examples. Matched twins share their opening, speaker schedule, length and scenario variables. Delayed variants reuse standard-test scenarios only. Another 410 real presumed-legitimate conversations enter mixed training, 73 are diagnostic validation, and 200 Enron conversations are independent FPR checks.

Neural fits use seeds 0, 1 and 2, 30 fixed epochs and a one-layer 64-unit GRU. Training is full-batch, so each epoch is a single optimizer update; section 5 tests whether 30 updates is enough. Frozen emotion distributions (7), deltas (7), and speaker flag (1) are contrasted with isolated-message, aggregate, TF-IDF and frozen DistilBERT references. Deterministic linear models run once. Thresholds use synthetic legitimate validation twins only; neither held-out labels nor real-Enron test outcomes enter fitting or calibration.

## 3. Core results: target 5% FPR

| Scorer | Standard AUC | Early recall | Actual test FPR |
| --- | --- | --- | --- |
| Position | 0.500 | 0.0% | 0.0% |
| Message | 0.448 | 0.0% | 0.0% |
| Aggregate | 0.484 | 1.7% | 3.3% |
| GRU | 0.557 | 0.0% | 8.9% |

AUC measures whole-conversation ranking, not early alerts. A correct empirical validation threshold does not guarantee test FPR. Full 1%/5%/10% operating-point results, actual FPRs and Wilson intervals remain in the saved metrics.

## 4. What failed and what the controls taught us

| GRU evaluation split | AUC | Early recall | Actual FPR |
| --- | --- | --- | --- |
| Unseen pattern | 0.513 | 0.0% | 9.7% |
| Unseen style | 0.527 | 0.0% | 2.8% |
| Both held out | 0.503 | 0.0% | 2.8% |
| Delayed ask | 0.595 | 51.7% | 82.2% |

The delayed-ask early-recall increase is accompanied by an even larger legitimate-twin false-alarm rate. We therefore treat it as failure to transfer calibration/timing, not successful robustness. These conversations add neutral setup and delay the ask; they are not validated subtle or adaptive evasion.

The timing result also changes with additional optimization; this does not establish why it changes. With 300 updates (section 5) the delayed-ask false-alarm rate falls to 3.9% and early recall to 5.0%, so the longer-trained GRU still gives no useful early warning there. The same longer training does not help on unseen scam patterns: AUC 0.394 for the unseen pattern and 0.466 with both pattern and style held out.

| Training / control | Standard AUC | Early recall |
| --- | --- | --- |
| Full GRU | 0.557 | 0.0% |
| No delta | 0.523 | 0.0% |
| No speaker | 0.571 | 0.0% |
| Emotion only | 0.523 | 0.0% |
| Delta + speaker | 0.505 | 0.0% |
| Shuffled observed history | 0.527 | 0.0% |
| Soft pre-ask training labels | 0.559 | 0.0% |

The observed-history shuffle control keeps the current turn fixed, permutes only observed history, and recomputes deltas. Small AUC differences do not establish a practically useful ordering advantage. The softer urgency/authority training labels did not rescue standard-test early recall. The GRU rows use 30 full-batch updates, where training-conversation AUC is low. Interpret these comparisons as conditional on that configuration. Section 5 refits all of them with longer training.

Paired bootstrap differences from the checkpoint are conditional on seed-0 fits and fixed thresholds. They are not confidence statements about deployment performance, unseen template families, or all training uncertainty. Multi-seed results are reported separately.

## Real-text and shortcut checks

| Scorer | Enron FPR, synthetic train | Enron FPR, mixed train |
| --- | --- | --- |
| Position | 0.0% | 0.0% |
| Aggregate | 14.0% | 5.0% |
| GRU | 0.3% | 0.0% |
| Frozen DistilBERT prefix | 36.0% | 6.0% |

The prior draft incorrectly described a large position-only Enron FPR spike; the saved rebuilt results show 0.0%, and that historical claim is excluded here. Low FPR on presumed-legitimate text does not establish recall on real scams. The full-transcript style probe reaches AUC 1.000, a warning that high template classification scores need not reflect generalizable manipulation detection.

## 5. Training length, early warning and supervision

The GRU is trained full-batch, so the 30 configured epochs are 30 optimizer updates. To test whether that is enough, we refit the synthetic-condition GRU from the saved frozen emotion features at four update counts, holding data, labels, architecture, learning rate, seeds and validation-only calibration fixed. Runtime versions are recorded in the new manifest; numerical reproduction is checked explicitly. The 30-update refits reproduce the saved predictions (largest per-turn difference 0.0e+00) within float32 tolerance. The full GRU is fit at four update counts; six additional variants are fit at 300 updates. Across three seeds, all 30 new fits retain weights, per-turn predictions and full metrics; independent replay verifies the weights reproduce predictions and that predictions reproduce the report.

| Updates | Train AUC | Standard AUC | Pre-ask AUC | Early recall | Test FPR | Unseen-pattern AUC | Enron FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 0.536 | 0.557 | 0.498 | 0.0% | 8.9% | 0.513 | 0.3% |
| 100 | 0.859 | 0.707 | 0.478 | 0.6% | 4.4% | 0.413 | 5.3% |
| 300 | 0.939 | 0.762 | 0.471 | 1.7% | 6.7% | 0.394 | 14.5% |
| 1000 | 0.998 | 0.782 | 0.450 | 1.1% | 6.1% | 0.390 | 11.2% |

Means over seeds 0, 1 and 2 at the 5% target. Train AUC is on the 240 synthetic training conversations. Pre-ask AUC scores each scam and its twin using only turns before the scam's ask; it uses the known ask position, so it is an offline diagnostic.

At 30 updates the GRU has low training-conversation AUC, which makes its near-chance standard-test AUC insufficient evidence about the value of emotion trajectories. Longer training raises whole-conversation AUC, but the pre-ask AUC stays at or below 0.5 and early recall stays near zero. The extra fit does not carry over to the unseen scam pattern, and false alarms on real Enron email rise. These exploratory comparisons support better whole-transcript ranking on familiar templates, without demonstrating useful early warning or transfer to unseen patterns. The tested update counts were inspected on existing tests; they are not a validation-selected operating model or a fresh confirmatory result.

| GRU variant | Standard AUC | Early recall | Test FPR | Pre-ask AUC |
| --- | --- | --- | --- | --- |
| Full GRU | 0.762 | 1.7% | 6.7% | 0.471 |
| No delta | 0.692 | 2.8% | 6.7% | 0.486 |
| No speaker | 0.757 | 0.0% | 2.8% | 0.443 |
| Emotion only | 0.724 | 1.7% | 3.9% | 0.476 |
| Delta + speaker | 0.698 | 2.8% | 7.8% | 0.460 |
| Shuffled observed history | 0.722 | 3.3% | 7.8% | 0.485 |
| Soft pre-ask training labels | 0.742 | 2.8% | 7.2% | 0.498 |

All variants refit with 300 updates, seeds 0, 1 and 2. Removing feature groups, shuffling observed history or softening pre-ask labels gives standard AUC between 0.692 and 0.757, against 0.762 for the full GRU, and no variant exceeds 3.3% early recall. These seed means are descriptive comparisons, without paired uncertainty for the differences; they do not establish a causal benefit of turn order or deltas. No tested variant demonstrates useful early warning. The shuffled-history control trains on one label per shuffled prefix, so its training differs from the full GRU in more than turn order.

Three benchmark properties motivate possible explanations; this study does not causally isolate them. First, the training labels mark every turn before the ask as legitimate, for scams and twins alike, which discourages pre-ask alerts but does not mathematically force zero early recall. The soft-label variant only relaxes this for urgency and authority turns. Second, before the ask a scam and its twin use different class-specific phrase banks at the authority turn two turns before the ask. Whether these contrasts convey independently valid warning information remains unverified. The urgency turns come from the same phrase bank for both classes, and other pre-ask turns are identical within each pair; urgency wording can differ because the shared bank is sampled independently. Third, every turn after the ask is word-for-word identical in the scam and its twin but labeled scam in one and legitimate in the other.

The third property matters most for scorers that see one turn at a time. They receive identical text with opposite labels, which cannot be distinguished by isolated text alone. This ambiguity could contribute to weak isolated-message performance; we have not established the cause of its below-chance ranking (standard AUC 0.448). A useful next design would separately annotate observable warning cues and eventual scam outcomes, and would give scams and twins pre-ask turns that differ in validated, independently written ways.

## 6. Following the November 16 feedback

The instructor asked whether meaningful early warning signs are present: compare missed scams with legitimate twins before the request, and check whether differences go beyond template wording. The earlier automated diff answered only whether strings differed. We correct its semantic overclaim and add controlled prefix diagnostics.

The new audit records all 192 paired test scenarios, their exact differing pre-ask turns and stored GRU alerts for all three seeds. On the standard test, all 60 scams are missed early at the target 5% point in every seed. All 60 pairs differ at authority turns; 15 also differ at urgency turns. These are lexical/provenance counts, not independently validated semantic judgments.

Generator inspection explains the contrast: scam authority turns and twin verification turns come from different class-specific banks by design. Urgency turns for both classes come from the same bank, drawn independently. Thus different urgency strings can express the same business pressure; unequal text is not automatically different intent.

## Offline pre-ask probe experiment

For each matched pair, cut both transcripts strictly before the annotated ask. Fit only on training-pair snapshots, and evaluate the existing test splits. Fit TF-IDF logistic and surface-style logistic probes on: original prefixes, authority-removed prefixes, urgency-removed prefixes, and identical first-two-turn openings. The known ask cutoff makes these offline diagnostics, not deployable early-recall measurements. This is exploratory reuse of existing tests, not fresh confirmatory evaluation.

| Pre-ask input | Style AUC | TF-IDF AUC | TF-IDF paired 95% interval |
| --- | --- | --- | --- |
| Original | 0.843 | 1.000 | [1.000, 1.000] |
| Authority removed | 0.547 | 0.554 | [0.475, 0.637] |
| Urgency removed | 0.844 | 1.000 | [1.000, 1.000] |
| Opening only | 0.500 | 0.500 | [0.500, 0.500] |

Intervals use 1,000 matched-pair resamples, conditional on the fitted probes. Shared template families and fitting uncertainty are not covered, so these are descriptive intervals, not real-world population guarantees.

Removing authority turns sharply reduces separability; removing urgency does not. But authority removal removes semantics and stylistic fingerprints together. The control localizes class information to a template contrast; it cannot identify how much is genuine warning content versus wording. The pre-ask style AUC is distinct from the earlier whole-transcript style AUC.

As a negative control, 100 within-pair training-label shuffles give standard-test TF-IDF AUC mean 0.514, range [0.108, 0.944]. The wide range is consistent with sensitivity to a small shared wording bank. This is a descriptive control, not a formal permutation significance test.

## 7. Reading actual paired errors

The following is an AI-assisted analyst reading of saved examples, not a blind human realism audit, independent intent annotation, or team-rater agreement study. Labels remain generator-assigned. Exact paired texts and every seed's score/threshold are saved for review.

## Explicit bypass cue | conversation 440, turn 10

Scam-side: Please update it on your end without a separate confirmation call, our bank is strict about timing.

Legitimate twin: Happy to send this over, though please confirm through your standard vendor verification process.

The scam-side text requests avoiding a confirmation call; the twin asks for standard verification. This is a plausible security-relevant content contrast. However, it is generated by class-specific banks and has not been shown to survive independently written paraphrases or legitimate exceptions.

## Secrecy with ambiguous context | conversation 360, turn 10

Scam-side: Please don't loop in anyone else on this, I want to keep it contained until it's announced.

Legitimate twin: I'll have Riley countersign once the PO is in the system.

Discouraging oversight contrasts with a countersign/normal-process request. Confidential acquisitions can also be legitimate, so secrecy alone does not establish malicious intent. The transcript lacks independent identity/authorization evidence.

## Workflow shortcut with ambiguous context | conversation 520, turn 10

Scam-side: I'm going to walk you through this directly, no need to open a separate ticket.

Legitimate twin: I'll go ahead and log a ticket so this is tracked properly on our end.

Avoiding a new ticket may indicate process bypass, but can also be ordinary IT workflow. The generator supplies the scam label; a human cannot establish intent solely from this phrase.

## Wording difference without established intent difference | conversation 360, turn 8

Scam-side: This has to go out within the hour, the counterparty is waiting on confirmation.

Legitimate twin: I know it's short notice but this window closes fast.

Both sides express deadline pressure. These lines come from the same urgency bank. Counting their inequality as proof of manipulation would overstate the evidence.

## What this answers, and what it leaves open

The audit establishes that pre-ask differences exist and are learnable in this benchmark, especially in authority/verification turns. Some examples plausibly change a requested process; others are ambiguous. It does not establish that every missed case contains independently meaningful warning signs or that a detector would generalize beyond templates. A blinded paraphrase/intent review remains necessary to answer that part of the instructor's question.

## 8. Learning, limitations and next steps

Calibration corrections, paired controls and delayed-ask failures changed how we interpreted the model. Prefix diagnostics localized information without establishing semantic validity. The training sweep shows why a weakly fit baseline cannot support a broad negative claim about emotion trajectories. Our rerun exactly reproduces the original 30-update predictions, but longer fits differ numerically from the earlier summary-only run. We report the new saved fits, without pooling runs or attributing differences to a proven cause; identical seeds do not guarantee identical long-training results across runtimes.

Longer training improves standard-template whole-transcript AUC in this exploratory sweep. Useful early warning, real-LLM generalization and real-world scam detection remain unestablished. Frozen DistilBERT uses token-mean embeddings and a logistic classifier; its prefix version averages observed turn embeddings. It is not a fine-tuned transcript model. Raw text itself is not a content-free style feature, and a high text AUC alone does not prove a shortcut.

The dataset is a small controlled template benchmark, with no independent real-scam test and no completed human realism audit. Provided Enron/ESConv/AnnoMI negatives are presumed legitimate; original threading and labels were not independently verified. Exact deduplication cannot exclude related threads or semantic duplicates. The same test sets were reused for exploratory diagnosis, and pair-level intervals do not account for dependence among shared template families.

The next scientific iteration should first have reviewers independently judge whether paired pre-ask texts differ in process/authorization, only style, both, or are indeterminate. Include same-intent paraphrases and legitimate confidentiality/urgent-work exceptions. Keep raters blind to generator labels, preserve disagreements, and verify ask positions. Then test a frozen detector on new scenario/wording families. Calibrate any length-matched threshold using validation examples only and retain fresh delayed-ask tests.

## 9. Reproduction and evidence

Historical model artifacts are preserved in outputs/corrected-mvp and outputs/investigation. Their saved source snapshots, model revisions, weights, dependency locks and per-turn predictions identify the experiments actually completed. The new audit is a separate artifact set under outputs/final-audit; it does not alter historical model outcomes.

| Command | Purpose |
| --- | --- |
| python -m unittest discover -s tests -v | Integrity and regression tests |
| python -m eval.verify_outputs outputs/corrected-mvp outputs/investigation | Recompute historical metrics |
| python -m eval.final_audit --out outputs/NEW-AUDIT | New paired-prefix diagnostics; existing directories protected |
| python -m eval.audit_uncertainty --audit outputs/NEW-AUDIT | Bootstrap the new saved probe predictions |
| python -m eval.training_length_check --out outputs/NEW-CHECK | Refit and save weights, predictions and metrics for all 30 fits |
| python -m eval.verify_training_length_check | Reload all weights; replay predictions and recompute metrics |
| python -m reporting.final_report | Generate FINAL_REPORT.md and final PDF from saved evidence |

Audit files: paired_examples.json (paired text, phase and model outcomes), prefix_probes.json (every diagnostic prediction), label_permutation_control.json (100 shuffled-label controls), paired_uncertainty.json, and manifest.json (input/source hashes). Verified training-length evidence: outputs/training-length-verified/ contains per-fit model.pt, predictions.npz, metrics.json and fit.json, plus aggregate summary.json, source.zip, runtime lock, input/source hashes and verification.json. Sisvanth's earlier summary-only outputs/training-length-check/ remains preserved separately. Reporting is reproducible and separate from training. The recorded demo is a separate submission artifact, to be prepared after this work.

Pretrained models used in the existing runs: j-hartmann/emotion-english-distilroberta-base and distilbert/distilbert-base-uncased. Exact revisions and token limits are recorded in outputs/investigation/manifest.json. The run source archives and repository history provide the methodological provenance; no unsupported historical performance figures are reused.

## Appendix: research context and implementation

## Related work

CAPE (Brabec et al., 2023) combines independent detectors across email text, images, metadata and communication context for BEC detection. Dorr et al. (2020) use linguistic and structural cues to identify asks and framing in social-engineering messages. Lumen (Shi et al., 2021) models six influence cues in text, including emotion and framing. These motivate our comparison, but we did not evaluate their systems on this benchmark.

Vishing-Tactics-Bench (Lee et al., 2026) studies turn-by-turn harm forecasting using 35,340 labeled scammer utterances across 5,645 synthetic Chinese calls. Its task and evaluation differ from our paired-template early-warning study. We make no exhaustive novelty claim, no claim that our masks isolate semantics from style, and no comparative performance claim against these papers.

References: Brabec et al., A Modular and Adaptive System for Business Email Compromise Detection (2023), https://arxiv.org/abs/2308.10776. Dorr et al., Detecting Asks in SE attacks: Impact of Linguistic and Structural Knowledge (2020), https://arxiv.org/abs/2002.10931. Shi et al., Lumen: A Machine Learning Framework to Expose Influence Cues in Text (2021), https://arxiv.org/abs/2107.10655. Lee et al., Vishing-Tactics-Bench: Forecasting Exploitation Trajectories in Voice Phishing Calls (2026), https://arxiv.org/abs/2609.07151.

## System design

data/ assembles synthetic pairs and provided real-negative snapshots. features/ caches frozen emotion and text representations. models/ contains position and message logistic scorers, the aggregate transform, the GRU and text references. experiments/ selects train/calibration/test pools and stores completed fits. eval/ computes metrics and replays saved evidence; reporting/ generates this PDF and matching Markdown from those artifacts.

The models receive different context. Position uses observed turn index. Isolated-message logistic regression uses the seven emotion values and speaker flag, excluding deltas. The aggregate averages the running mean and running maximum of message scores. The one-layer 64-unit GRU receives emotion, previous-turn deltas and speaker. It uses Adam with learning rate 0.01. Original neural fits use seeds 0, 1 and 2; deterministic linear baselines run once. The longer sweep changes update counts and explicitly named variants, not the frozen feature encoder.
