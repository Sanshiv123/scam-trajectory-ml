# Emotional Trajectory Detection of Social Engineering — Final Project Report

**Team 6:** Sanchusri Kavitha Babu, Rahul Ajith Kumar, Sisvanthkumar Sathivadivel
**Code:** https://github.com/Sanshiv123/scam-trajectory-ml/tree/sanchu/final-submission

This report covers the project from the original MVP through this final
submission: the MVP, feedback on it, the rebuilt checkpoint, feedback on that,
and the new analysis this submission adds in response. Every number below
comes from saved artifacts in the repository (`outputs/investigation/`,
`outputs/corrected-mvp/`, `outputs/final-audit/`), not a re-typed or historical
figure.

---

## 1. The question, scope and conclusion

Social-engineering attacks (BEC, vishing) build trust over several turns before
the harmful ask. By the time a single message looks suspicious on its own, the
ask may already have landed. Catching the escalation before that turn, not
just classifying the finished conversation afterward, is the useful version
of this problem.

Can an ordered sequence of per-turn emotion features detect a harmful request
earlier than a single-message detector, at a comparable false-alarm rate? We
also tested whether any advantage transfers to an unseen escalation pattern, an
unseen phrasing style, a longer delayed-ask conversation, and real (non-synthetic)
legitimate text.

The revised trajectory GRU reaches standard-test AUC 0.557 and 0% early recall
at a target 5% operating point; observed test FPR is 8.9%. This does not
demonstrate useful early warning. A follow-up audit (Section 7) finds
exploitable pre-ask text differences, concentrated in one template-specific
contrast (authority vs. verification turns). It localizes where the
benchmark's remaining signal lives; it does not establish that this signal is
genuine manipulation content rather than wording, or that it would generalize
beyond this benchmark's templates.

## 2. Related work

Most deployed phishing/BEC detection scores a single message or sender, not a
conversation. CAPE (Brabec et al., 2023, https://arxiv.org/abs/2308.10776), a
BEC detector that has run in production at Cisco for over two years, combines
email text, images, metadata and communication context into one score per
message. Dorr et al. (2020, https://arxiv.org/abs/2002.10931) detect the
harmful "ask" itself using linguistic and structural cues, without training
data, but score individual email clauses rather than a conversation in
progress. Lumen (Shi et al., 2021, https://arxiv.org/abs/2107.10655) is
closer to our feature design -- it exposes six influence cues in text,
including emotion and framing -- but it also classifies a block of text
rather than a sequence of turns.

The closest prior work is Vishing-Tactics-Bench (Lee et al., 2026,
https://arxiv.org/abs/2609.07151), which defines "Exploitation Trajectory
Forecasting": predicting at each turn of a vishing call whether it will reach
information-gathering or financial-exploitation stages, over 35,340 labeled
scammer utterances across 5,645 calls. It is the one benchmark we found built
around scoring escalation turn by turn rather than classifying a finished
conversation. From its description, it does not pair each scam with a
legitimate twin that shares everything except the harmful content, and it
does not report a shortcut audit (whether length, writing style, or raw text
alone solves the benchmark) -- which is exactly what this project adds: a
matched-twin design built to isolate the earliness signal from those
confounds, tested against its own shortcuts and, in this final submission,
against a causal masking control, before trusting the result.

## 3. Project arc

| Stage | Date | What happened |
|---|---|---|
| MVP + evaluation pipeline | Oct 28 | First working pipeline: 4 scorers (position, message-level, running-aggregate, trajectory GRU), synthetic matched-twin data, AT@FPR earliness metric. |
| Instructor feedback on MVP | — | Called the prototype, baselines and earliness metric a good start, but flagged three concrete issues: (1) validation FPR could exceed its own target; (2) pre-ask training labels deserved investigation; (3) the "generator" holdout changes template style, not a real LLM. |
| Investigation & iteration checkpoint (rebuilt) | Nov 11 | Full rebuild addressing all three points: conservative tie-aware calibration with reported actual FPR, a soft pre-ask-label experiment, explicit "style not LLM" labeling throughout. Added real-data mixing, a delayed-ask stress test, 9 feature/causal ablations, shortcut probes, and text-model references (TF-IDF, frozen DistilBERT), all averaged over 3 training seeds. |
| Instructor feedback on checkpoint | Nov 16 | Confirmed the delayed-ask "improvement" is a calibration failure (false alarms rise even more than recall does), confirmed early recall is still 0% after the label experiment, and asked for a specific audit: compare missed scams against their legitimate twins before the request and check whether any difference goes beyond template wording. |
| First audit pass | Nov 17 | A lexical-only diff (`eval/preask_divergence_audit.py`) found text differences before the ask in all 60 missed scams. It overstated this as a "content difference" -- unequal strings alone do not establish manipulative intent. |
| Final audit, corrected | Nov 28 | A paired-prefix probe with authority/urgency masking, a label-shuffle negative control, and multi-seed GRU results (Section 7) localizes the signal and withdraws the earlier overclaim. This final report draws the project's bounded conclusions. |

## 4. System design

The pipeline has four stages. `data/` generates matched-twin synthetic
conversations (and loads the real Enron/ESConv/AnnoMI threads for the
real-data experiments). `features/` turns each turn into a 7-dim emotion
distribution, its turn-to-turn change, and a speaker flag, using a frozen
pretrained emotion classifier. `models/` scores each turn with one of four
scorers (position-only, isolated-message, running aggregate, trajectory
GRU). `eval/` and `reporting/` calibrate a threshold on synthetic validation
twins, compute AUC/early-recall/observed-FPR, and independently re-verify
every saved metric against the raw predictions before a run counts as
complete. Full code layout is in `ARCHITECTURE.md`.

The core goal we committed to was the four-scorer comparison with the AT@FPR
earliness metric on synthetic matched-twin data. The stretch goals we
actually pursued were real-data mixing, the delayed-ask stress test, the
causal shuffled-prefix control, the soft pre-ask label experiment, shortcut
probes, and -- new in this submission -- the paired-prefix masking audit with
its negative control. All of them ran to completion.

## 5. What we tried

- **Four core scorers** on per-turn emotion features (7-dim distribution, 7-dim
  turn-to-turn change, 1-dim speaker flag): position-only, isolated-message
  logistic regression, a running mean/max aggregate, and a 1-layer 64-unit GRU.
- **Real-data mixing**: 410 real Enron/ESConv/AnnoMI conversations mixed into
  training, 73 held out for validation, 200 separate Enron threads held out
  purely for an independent false-positive check never used in training or
  calibration.
- **Nine ablations**: GRU and logistic variants with/without delta features,
  with/without the speaker flag, emotion-distribution-only.
- **A causal shuffled-prefix control**: shuffle only the turns already seen,
  keep the current turn fixed, recompute deltas — isolates whether the model
  uses turn *order* or just turn *content*.
- **A soft pre-ask label experiment**: give urgency/authority turns in
  *training* patterns a softer positive label, to see whether that teaches the
  model to generalize escalation itself rather than memorizing the trained
  pattern. Held-out pattern labels were never touched.
- **A delayed-ask stress test**: the same scam patterns, stretched to 20-32
  turns with the ask pushed to 70-95% of the way through, twins matched on the
  same length/speaker schedule/position.
- **Shortcut probes**: can conversation length alone, or surface writing style
  alone, or raw text (TF-IDF / frozen DistilBERT embeddings) separate scam from
  legitimate without reading escalation at all?
- **A paired-prefix masking audit (this report's new addition)**: cut every
  missed-scam/twin pair strictly before the ask, fit probes on the original
  text and on versions with the authority turn removed, the urgency turn
  removed, and only the opening kept, to localize which phase actually carries
  separable information -- plus a 100-run label-shuffle negative control
  (Section 7).

## 6. What we found

**Standard test** (in-distribution, target 5% FPR, mean over 3 seeds):

| Scorer | AUC | Early recall @5% | Observed FPR @5% |
|---|---:|---:|---:|
| Position-only | 0.500 | 0.0% | 0.0% |
| Isolated-message | 0.448 | 0.0% | 0.0% |
| Running aggregate | 0.484 | 1.7% | 3.3% |
| Trajectory GRU | 0.557 | 0.0% | 8.9% |

**GRU generalization:**

| Split | AUC | Early recall @5% | Observed FPR @5% |
|---|---:|---:|---:|
| Held-out pattern | 0.513 | 0.0% | 9.7% |
| Held-out style | 0.527 | 0.0% | 2.8% |
| Held-out both | 0.503 | 0.0% | 2.8% |
| Delayed-ask ("slow") | 0.595 | 51.7% | 82.2% |

The GRU is the only scorer consistently above chance on classification
(AUC 0.50-0.60 across every split), but it produces **0% early recall on the
standard test and every held-out split** — it cannot tell a scam from its
twin *before* the ask turn at a usable false-alarm rate, even though it can
tell them apart by the end of the conversation.

The delayed-ask result looked promising at first glance (51.7% early recall)
but the same threshold produces an 82.2% false-positive rate on that split's
*legitimate* twins — worse than flipping a coin. This is a calibration/timing
transfer failure: a threshold tuned on short conversations does not transfer
to long ones, not a genuine robustness gain.

The soft pre-ask label experiment did not rescue early recall (still 0.0% on
standard test). The shuffled-prefix causal control scores close to the real
model (AUC 0.527 vs 0.557), meaning the GRU is not obviously exploiting
turn *order* beyond what single-turn content already gives it.

**Real-text and shortcut checks:**

| Scorer | Enron FPR, synthetic train | Enron FPR, mixed train |
|---|---:|---:|
| Position-only | 0.0% | 0.0% |
| Aggregate | 14.0% | 5.0% |
| GRU | 0.3% | 0.0% |
| Frozen DistilBERT prefix | 36.0% | 6.0% |

Mixing real negatives into training lowers every scorer's real-Enron
false-positive rate, most sharply for the aggregate and frozen-DistilBERT
references. Position-only stays at 0.0% in both conditions -- a prior draft of
this report described a large position-only Enron spike, which the saved,
rebuilt results do not show; that historical claim is withdrawn here. Low FPR
on presumed-legitimate text does not establish recall on real scams, since we
have no independent real-scam test set.

Shortcut probes were the most actionable finding: conversation length alone
reaches AUC 0.62, and raw surface style/text reaches **AUC 1.000** on the
synthetic test. TF-IDF and frozen-DistilBERT text references also hit AUC
1.000. This means the synthetic benchmark can be solved by surface features
alone — length, raw text, writing style — with no reading of escalation
involved. Any result on it, positive or negative, depends on checking this
first.

## 7. New analysis: auditing the missed scams (answering the Nov 16 feedback)

The checkpoint feedback asked specifically: for scams the model missed,
compare them against their legitimate twins *before* the request, and check
whether any differences go beyond template wording.

**First pass, and why it overstated the finding.** We built
`eval/preask_divergence_audit.py`, which pulls every conversation the headline
model missed on the standard test split (60 conversations), finds its matched
twin by `pair_id`, and diffs their turns strictly before the ask. All 60
pairs differ at the authority-phase turn (15 also at urgency). That script
labeled this a "content difference" -- but it only measures string
inequality. Different strings do not by themselves prove different intent,
so that label overstated what the diff actually shows. `PROJECT_STATUS.md`
and this report withdraw that specific claim; the script and its original
output are kept as a historical, lexical-only artifact.

**The corrected audit.** For each matched pair, we cut both transcripts
strictly before the annotated ask, fit probes only on training-pair
snapshots, and evaluate on the existing test splits -- on the original
pre-ask text, with the authority turn removed, with the urgency turn removed,
and with only the identical opening kept. Because the cutoff uses the known
ask position, these are offline diagnostics, not a deployable early-recall
measurement.

| Pre-ask input | Style AUC | TF-IDF AUC | TF-IDF paired 95% interval |
|---|---:|---:|---|
| Original | 0.843 | 1.000 | [1.000, 1.000] |
| Authority removed | 0.547 | 0.554 | [0.475, 0.637] |
| Urgency removed | 0.844 | 1.000 | [1.000, 1.000] |
| Opening only | 0.500 | 0.500 | [0.500, 0.500] |

Removing the authority turn collapses separability (TF-IDF AUC 1.000 to
0.554); removing urgency does not move it. Generator inspection explains why:
scam authority turns and twin verification turns are drawn from different,
class-specific wording banks by design, while urgency turns for both classes
are drawn from the *same* bank, so unequal urgency strings can still express
the same ordinary business pressure. This localizes the benchmark's
remaining class information to one template contrast. It does not establish
how much of that is genuine warning content versus wording, since authority
removal strips semantics and stylistic fingerprint together.

As a negative control, 100 within-pair training-label shuffles give
standard-test TF-IDF AUC mean 0.514, range [0.108, 0.944] -- consistent with
sensitivity to a small, shared wording bank rather than a stable signal.

**Reading actual paired errors** (an AI-assisted analyst reading of saved
examples, not a blind human realism audit or independent intent annotation;
labels remain generator-assigned):

- Conversation 440, turn 10 -- scam: *"Please update it on your end without a
  separate confirmation call, our bank is strict about timing."* Twin:
  *"Happy to send this over, though please confirm through your standard
  vendor verification process."* A plausible security-relevant contrast
  (avoiding verification vs. requesting it), but generated by class-specific
  banks and not shown to survive independent paraphrase.
- Conversation 360, turn 10 -- scam: *"Please don't loop in anyone else on
  this, I want to keep it contained until it's announced."* Twin: *"I'll have
  Riley countersign once the PO is in the system."* Discouraging oversight vs.
  a normal countersign step -- though confidential legitimate deals exist too,
  so secrecy alone doesn't establish intent here.
- Conversation 360, turn 8 -- scam: *"This has to go out within the hour, the
  counterparty is waiting on confirmation."* Twin: *"I know it's short notice
  but this window closes fast."* Both express deadline pressure from the same
  urgency bank; counting this pair's inequality as manipulation would
  overstate the evidence.

**What this answers, and what it leaves open.** The audit establishes that
pre-ask differences exist and are learnable in this benchmark, concentrated
in authority/verification turns. Some examples plausibly change a requested
process; others are ambiguous between scam pressure and ordinary business
urgency. It does not establish that every missed case carries independently
meaningful warning signs, or that a detector trained on this would
generalize beyond the template wording. A blinded paraphrase/intent review,
not yet done, is the remaining step to answer that part of the Nov 16
feedback (Section 12).

## 8. What worked / what didn't

**Worked:**

- Catching and fixing real evaluation bugs from the MVP (threshold ties,
  final-length leakage in the position baseline, ungrounded vocabulary in the
  opening-leakage probe) — the kind of correction that changes whether a
  result can be trusted at all, not just its magnitude.
- The causal shuffled-prefix control, which gives a real answer to "is the
  model using sequence information" rather than an assumption.
- Building reproducible, seed-averaged, immutable experiment runs with
  independent metric verification — removing "did we get the same numbers
  twice" as a source of doubt.
- The paired-prefix masking audit, which gives a concrete, falsifiable answer
  to exactly what the Nov 16 feedback asked, instead of a general restatement
  of the limitation -- and its negative control, which tests whether that
  answer is actually stable.
- Catching our own first-pass audit overstating a lexical difference as a
  content/manipulation difference, and correcting it with a masking control
  and a withdrawn-claim note in `PROJECT_STATUS.md`, instead of leaving the
  stronger-sounding version in the final report.

**Didn't work:**

- The trajectory GRU does not demonstrate useful early warning on the
  standard benchmark (0% early recall at every realistic FPR target).
- The delayed-ask "improvement" is not real robustness — it's explained by a
  calibration/timing mismatch, and the feedback caught this correctly.
- The soft pre-ask label experiment did not change the standard-test result.
- The synthetic benchmark itself is compromised as an evaluation of "reading
  escalation" specifically, because trivial surface features (length, style,
  raw text) solve it almost perfectly — so a model that scored well on it
  would not have proven much either.
- The masking audit localizes where pre-ask signal lives (authority turns)
  but cannot show that signal is semantically meaningful rather than a
  template wording artifact -- that requires the human review in Section 12.

## 9. Challenges and mitigation

- Calibration could silently exceed its target FPR on tied or small
  validation sets. We tested for this directly and report observed, not
  assumed, FPR on every split.
- Pre-ask training labels could leak the answer into the model. We tested a
  soft-label variant that only touches training patterns, confirmed held-out
  test labels are never altered, and reported that it did not rescue early
  recall rather than counting "we tried a fix" as success.
- The synthetic benchmark itself could be solvable by shortcuts unrelated to
  escalation. We built shortcut probes (length, style, raw text)
  specifically to check this, and they did find a shortcut -- which is why
  the benchmark's results are treated with real caution rather than taken at
  face value.
- A model that looks safe on synthetic legitimate text could still misfire
  on real text. We held out 200 real Enron threads purely for an independent
  false-positive check, never used in training or calibration.
- Comparing nine ablations across three seeds each is easy to get wrong
  silently. Every run independently re-verifies its own saved metrics
  against raw predictions before it counts as complete, so a result that
  looks good but doesn't reproduce from its own predictions cannot ship.
- A text-difference audit is easy to overclaim as a semantic/manipulation
  finding. Our own first pass did this; the fix was a masking control that
  separates "the strings differ" from "we know why they differ," plus a
  negative control (label shuffles) and an explicit, saved flag
  (`human_annotation_completed: false`) marking what's still unverified.

## 10. What we learned

- A 0% early-recall result is not proof there is no signal before the ask.
  The masking audit localizes real pre-ask text differences to the authority
  phase specifically -- but localizing a difference is not the same as
  proving it's a meaningful warning sign, and we corrected our own report
  for conflating the two.
- Two of the three most useful findings (the real-data FPR behavior across
  scorers, the shortcut probes hitting AUC 1.000) are about the benchmark,
  not the model. A matched-twin generator needs its own shortcut audit
  before its numbers mean anything.
- Each round of feedback pointed at one checkable claim (calibration, label
  leakage, generalization scope, and finally the pre-ask audit itself), and
  acting on each -- including re-auditing our own audit -- produced this
  project's strongest results.
- A clearly explained negative result, with its own overclaims corrected, is
  worth more here than an unexplained higher number. Every claim in this
  repo traces to a saved artifact (`PROJECT_STATUS.md`, `FINDINGS.md`, the
  run manifests, `outputs/final-audit/manifest.json`).

## 11. Limitations

This remains a controlled template benchmark: four fixed BEC/vishing patterns,
four text-substitution "styles" standing in for different LLMs (not actual
multi-model generation), no completed human realism audit, and no independent
real-scam test set. `outputs/final-audit/manifest.json` records this
explicitly: `human_annotation_completed: false` and
`independent_paraphrase_validation_completed: false`. The delayed-ask test
changes setup length and ask timing, not adaptive or subtle evasion. Real
conversations (Enron/ESConv/AnnoMI) are presumed legitimate based on the
provided source files; their original collection and threading were not
independently re-verified. Paired-bootstrap and multi-seed uncertainty
intervals do not capture calibration or training-distribution uncertainty
beyond what was explicitly measured, and the masking audit's label-shuffle
control is a descriptive check, not a formal significance test.

## 12. Future directions

- Run a blinded paraphrase/intent review: have reviewers who cannot see the
  generator label judge whether each paired pre-ask text differs in
  process/authorization, only in style, both, or neither -- including
  same-intent paraphrases and legitimate confidentiality/urgent-work
  exceptions. This is the direct next step the masking audit's own
  limitation points to (Section 7).
- Once that review exists, test a frozen detector on new scenario/wording
  families, calibrating any length-matched threshold on validation examples
  only, and retain fresh delayed-ask tests rather than reusing the current
  ones.
- Replace the four text-substitution "styles" with actual multi-model LLM
  generation, and repeat the shortcut-probe check on that data.
- Calibrate the delayed-ask split on its own length-matched validation set
  instead of reusing the standard-test threshold, to separate a real
  robustness gain from a timing artifact.
- Build an independent real-scam test set. The current real-data check only
  validates the false-positive side (legitimate text), not true scams.

## 13. Reproducing this report

```bash
pip install -e .
python -m unittest discover -s tests -v
scam-trajectory --config configs/investigation.json --run-name <name>
python -m eval.verify_outputs outputs/corrected-mvp outputs/investigation
python -m eval.final_audit --out outputs/NEW-AUDIT   # Section 7 diagnostics
python -m eval.audit_uncertainty --audit outputs/NEW-AUDIT
```

`outputs/final-audit/` holds the saved evidence this report's Section 7 reads
(paired text, every seed's score/threshold, probe predictions, label-shuffle
controls, and `manifest.json` with input/source hashes); existing result
directories are never overwritten by a new run. `python -m
reporting.final_report` regenerates that evidence's data-driven tables; the
prose sections here (Related work, System design, Challenges and mitigation,
Future directions) are hand-authored on top of it and the submitted PDF is
rendered from this Markdown via pandoc. Full per-split, per-seed tables are
in `outputs/investigation/REPORT.md` and `summary.csv`; this report
summarizes them rather than duplicating every row.
