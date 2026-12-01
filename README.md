# Emotional trajectory detection of social engineering

Team 6: Sanchusri Kavitha Babu, Rahul Ajith Kumar, Sisvanthkumar Sathivadivel.

This branch rebuilds the investigation checkpoint from the original October MVP
(commit 67cddb6 on main). Every new result comes from the code and artifacts in
this branch. The previous investigation branch is not merged.

Read [PROJECT_STATUS.md](PROJECT_STATUS.md) for the current scientific assessment
and [ARCHITECTURE.md](ARCHITECTURE.md) for the code layout. The model's weak results
are preserved as evidence; restructuring the code does not improve those metrics.

This branch (`sanchu/final-submission`) is the final project submission. Start
with `FINAL_REPORT.md` / `output/pdf/FINAL_REPORT.pdf` for the project's conclusions.

The November 28 final audit follows the instructor's Nov 16 feedback. It compares
actual paired pre-ask text across all three GRU seeds, tests authority/urgency
removal and identical openings, and runs 100 training-label shuffles
(`outputs/final-audit/`). It does not infer semantic meaning from string
inequality. Independent human intent/realism validation remains uncompleted and
is not claimed.

The earlier `eval/preask_divergence_audit.py` / `outputs/investigation/preask_divergence_audit.json`
is retained as a historical lexical-difference artifact. Its original field name
overstated the finding as a "content difference"; the script and `FINAL_REPORT.md`
now describe it as a text difference only, and the new final audit above is the
current evidence for this question.

The GRU trains full-batch, so each configured epoch is one optimizer update. The
verified training-length check in `outputs/training-length-verified/` refits it
from the saved features with 30 to 1000 updates. The reported 30-update GRU
underfits (train AUC 0.536); longer training improves standard-template
whole-conversation AUC without demonstrating useful early warning. All 30 fits
retain weights and per-turn predictions, independently replayed by
`eval.verify_training_length_check`. These are exploratory comparisons on
reused tests, not a validation-selected final model. See Section 7 of
`FINAL_REPORT.md`.

## Setup and commands

Use Python 3.12 or newer and an isolated environment. The commands below are
for Windows PowerShell; on macOS or Linux use `.venv/bin/python` instead. The
extra PyTorch index only selects the smaller CPU build and can be dropped.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiments.py --config configs/investigation.json --run-name trial-01 --dry-run
.\.venv\Scripts\python.exe -u run_mvp.py --run-name trial-01
.\.venv\Scripts\python.exe -u run_experiments.py --config configs/investigation.json --run-name trial-01
```

The first feature extraction downloads pretrained model weights. No paid API
or generated LLM conversations are required. Model/text features are cached in
`.cache/`; this directory and `.venv/` are ignored by Git. For exact package
versions use a completed run's `requirements-lock.txt` with the CPU index above.
Model revisions, truncation settings and source hashes are saved in manifest.json.

Default runs use seeds 0, 1 and 2 and 30 epochs. GRU training is full-batch,
so 30 epochs are 30 optimizer updates (see the training-length check).
`--seeds`, `--epochs`, and
`--threads` configure runs, and their values are saved. `--prepare-only` downloads
models and caches features without training. `--skip-text` omits frozen DistilBERT
references (it still runs TF-IDF). Completed run folders contain `COMPLETE` and
cannot be overwritten. Use a fresh `--run-name` for another experiment; its outputs
go under `outputs/runs/<mode>-<name>/`. Prepared and failed directories are also
preserved. `run_state.json` records the outcome. Feature caches are shared across
run names, so a prepared run can seed a later, separately named training run.

The JSON files in `configs/` contain the actual dataset counts and training
settings. CLI overrides are validated and saved after resolution. `--dry-run`
prints the configuration and destination without loading models or writing files.

The editable install also provides `scam-trajectory`, `scam-trajectory-verify`,
`scam-trajectory-report` and `scam-trajectory-final-report` commands. Work from the repository checkout, where the
versioned configs and external data live. Reporting dependencies are optional;
install with `pip install -e ".[report]"` if not using the bundled artifact runtime.

## Evidence and outputs

- `outputs/corrected-mvp/`: corrected evaluation of the original v1 templates.
- `outputs/investigation/`: new v2 benchmark and all investigation experiments.
- Each run includes `REPORT.md`, `summary.csv`, `manifest.json`, a dependency lock,
  exact `dataset.json`, dataset audit, and error inventory.
- Each experiment/seed saves `metrics.json`, per-turn `predictions.npz`,
  per-conversation CSV, and fitted model weights where applicable.
- `paired_bootstrap.json` contains paired differences conditional on seed-0 fits;
  the report also shows variability across three training seeds.
- `human_audit_PENDING.csv` is an unfilled worksheet, not completed annotations.
- The root-level October PDF and `outputs/report.txt` / original plots are
  **archival results with the old evaluation**, retained for comparison only.
- `FINAL_REPORT.md` / `output/pdf/FINAL_REPORT.pdf`: the final submission report —
  full project arc, results, and the new pre-ask audit.
- `eval/preask_divergence_audit.py` / `outputs/investigation/preask_divergence_audit.json`:
  original lexical comparison, not a semantic audit. The corrected script writes
  separately under `outputs/final-audit-lexical/` and preserves the old file.
- `outputs/final-audit/`: current paired examples, offline probe predictions,
  label-shuffle controls, descriptive uncertainty, source snapshot, input hashes
  and independently verified deterministic refits.
- `eval/training_length_check.py` / `outputs/training-length-verified/`: the GRU
  and its ablations/controls refit from saved features with more optimizer
  updates. The 30-update refit is checked against the saved predictions first.
  Run it with `python -m eval.training_length_check --out outputs/NEW-CHECK`
  (about 7 minutes on CPU); it never overwrites an existing folder. Verify a
  new run with `python -m eval.verify_training_length_check --check outputs/NEW-CHECK`.
  Each fit saves `model.pt`, `predictions.npz`, `metrics.json`, `summary.json`
  and `fit.json`. Sisvanth's original summary-only `outputs/training-length-check/`
  is preserved separately.

The completed results in `outputs/corrected-mvp/` and `outputs/investigation/`
remain immutable through the code refactor. Their source snapshots describe the
code actually used at the time; the current default config presets reproduce
those datasets exactly. Every new full run verifies its metrics against its saved
predictions before marking itself complete.

Generate the checkpoint PDF from a completed investigation run with the bundled
artifact Python (which includes ReportLab), or install ReportLab in a separate
reporting environment:

```powershell
python build_report.py --run outputs/investigation
```

Output: `output/pdf/Investigation_Iteration_Checkpoint_Rebuilt.pdf`.
The full machine-generated tables remain in `outputs/investigation/REPORT.md`.

## Final report and audit reproduction

From the repository root, using the ML environment:

```powershell
python -m eval.final_audit --out outputs/NEW-AUDIT
python -m eval.audit_uncertainty --audit outputs/NEW-AUDIT
python -m eval.verify_outputs outputs/corrected-mvp outputs/investigation
python -m eval.verify_final_audit
python -m eval.verify_training_length_check
```

The new probes fit on training pairs only. Their pre-ask cutoff is selected using
the known ask annotation, so they are offline diagnostics, not operational early
recall. Masking authority removes wording and meaning together; it localizes class
information but cannot disentangle semantics from template artifacts. The label
shuffles and pair bootstrap are descriptive controls, not real-world guarantees.
A fresh training-length sweep (`python -m eval.training_length_check --out
outputs/NEW-CHECK`) takes about 7 minutes on CPU and never overwrites an
existing folder. `python -m reporting.final_report` regenerates the
data-driven base for the final audit's and training-length check's results
and figures; the prose sections of `FINAL_REPORT.md` (Related work, System
design, Challenges and mitigation, Future directions) are hand-authored on
top of that evidence, not generated by this script, and the submitted PDF is
rendered from the full Markdown via pandoc.

## Corrections to the original MVP

1. Conservative empirical threshold calibration respects `score >= threshold`,
   including tied scores and small validation sets. Report actual FPR and Wilson
   intervals on validation and each test, rather than assuming target FPR is met.
2. Position features use absolute observed turn index; they do not reveal the
   unknown final conversation length.
3. The isolated-message baseline uses emotion distribution and speaker only.
   Models using delta features explicitly have adjacent-turn context.
4. The opening probe fits TF-IDF inside grouped folds, keeping scam/twin pairs
   together. It is an opening-specific check, not proof of general dataset validity.
5. Reports are generated from metrics; no hard-coded historical findings.

The corrected MVP preserves the v1 templates to isolate evaluation changes. Its
unrealistic pre-ask monologues are retained only as a historical comparison.

## Rebuilt investigation

The v2 generator alternates speakers before and after the ask. Scam/twin pairs
share their opening, recipient replies, length, speaker schedule, amount and
deadline. Scenario identities are unique across train/validation/test. Four named
styles are text substitutions, not GPT/Claude/Llama/Qwen model generations.

Experiments include:

- Position, isolated-message, aggregate, and GRU on matched synthetic twins.
- Real-negative-mixed training: 410 real training conversations and 73 diagnostic
  validation examples; 200 separate Enron examples measure false positives.
  Calibration uses synthetic legitimate validation twins in both conditions.
- Five GRU feature configurations, plus corresponding logistic feature variants.
- Causal shuffled-prefix control: shuffle only past turns, retain the current
  turn and recompute deltas; train on prefixes with last-turn supervision.
- Soft pre-ask training labels on urgency/authority turns from training patterns
  only; test ask labels never change.
- Paired long/delayed-ask tests: 20-32 turns, ask at 70-95% of the transcript.
- Whole-transcript length/style shortcut probes, a legitimate-source probe,
  TF-IDF message/prefix baselines, and frozen DistilBERT message/prefix references.
- Pre-ask emotion separation diagnostics, error inventory and pending human audit.

The long test adds neutral setup before pressure; it is not validated subtle or
adaptive evasion. Frozen DistilBERT + logistic regression is not a fine-tuned
DistilBERT ceiling. These distinctions are retained in the checkpoint report.

## Scientific limits

This is a controlled template benchmark. There is no independent real-scam test
set, completed human realism audit, actual multi-LLM generation, or restyled
Enron experiment. Perfect transcript classification can coexist with zero early
recall and does not by itself establish a shortcut. Small samples at a 1% target
are especially uncertain. Paired bootstrap intervals do not include training or
calibration uncertainty; seed ranges address only observed fit variability.

External data are provided JSON snapshots. The Enron reconstruction script is
not available, and presumed legitimate labels/threading are not independently
verified. Inputs are hashed and deduplicated exactly before splitting, but related
threads or semantic near-duplicates may remain. Real conversations are capped
at the first 64 turns; truncation counts and transformer token limits are recorded.

Historic claims from the other checkpoint are not treated as targets. Any claim
in the rebuilt submission must be supported by the new artifacts.
