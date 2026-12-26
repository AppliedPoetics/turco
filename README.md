# Form model — M0 symbolic analyzer

This repository implements the first milestone of the poetry form-model
outline: **CMUdict + Prosodic + rhyme detection, a structured form record per
poem, and disagreement reports against the Haider and Chicago gold labels**.
It does not generate poems or train subjective labels.

## What is included

- English plain-text parsing with stable line numbers and stanza breaks.
- Vendored upstream CMUdict ARPABET variants, stress markers, and rime tools.
- Prosodic 3.10 IPA syllables, best metrical parses, classical feet, and
  retained alternative parses with explicitly heuristic ambiguity weights.
- Within-stanza perfect/slant/assonance rhyme relations, pair evidence, and
  normalized rhyme schemes.
- Haider EPG64 TEI and Chicago raw-corpus readers.
- JSON summaries plus JSONL disagreement and data-issue logs.
- Pinned corpus downloads, package resources, tests, and schema/license docs.

## Setup

Python 3.12 is recommended. The project uses `uv` in the commands below, but a
normal virtual environment and `pip` work as well.

```bash
uv python install 3.12
uv sync --python 3.12 --extra dev
```

`uv.lock` pins the resolved dependency set. Equivalent `venv`/`pip` setup also
works: install the project with `.[dev]` in a Python 3.12 environment.

Prosodic uses **eSpeak** for words missing from its dictionary. On Debian or
Ubuntu:

```bash
sudo apt-get install espeak-ng libespeak-ng1 libespeak-ng-dev
```

See Prosodic's documentation for macOS and Windows eSpeak installation.
Analysis still works for dictionary-covered words without eSpeak, but coverage
and evaluation results will differ.

## Analyze a poem

Blank lines delimit stanzas. Output is JSON on stdout by default.

```bash
.venv/bin/form-analyzer analyze poem.txt --output poem.form.json
cat poem.txt | .venv/bin/form-analyzer analyze -
```

Skip expensive or unneeded stages:

```bash
.venv/bin/form-analyzer analyze poem.txt --no-meter
.venv/bin/form-analyzer analyze poem.txt --no-rhyme
.venv/bin/form-analyzer analyze poem.txt --rhyme-types perfect
```

The default accepts `perfect,slant`; `perfect,slant,assonance` is also
available. Run whole-form checks with `--forms all` or a comma-separated list,
for example `--forms villanelle,pantoum`. See
[the form-record guide](docs/form-record.md) and
[whole-form specifications](docs/form-specs.md) for fields and limitations.

## Reproduce the M0 evaluation

Fetch the exact pinned, sparse corpus checkouts:

```bash
.venv/bin/python scripts/fetch_m0_data.py
```

Run both evaluators:

```bash
.venv/bin/form-analyzer evaluate-haider data/sources/haider
.venv/bin/form-analyzer evaluate-chicago data/sources/chicago
```

Each writes `summary.json`, `disagreements.jsonl`, and `data_issues.jsonl`
under `reports/m0/<dataset>/`. After both runs, render a compact overview with
`.venv/bin/python scripts/render_m0_report.py`; it writes `reports/m0/report.md`.
For a quick smoke run, add `--limit 2` to Haider
(poems) or `--limit 10` to Chicago (stanzas). Chicago also supports
`--authors wyatt,pope` and `--rhyme-types`.

The M0 gate in the outline is to **measure and report** agreement; it does not
specify a minimum passing percentage. Reports therefore describe measurement
coverage and errors separately and do not invent a pass/fail threshold.

## Version 0.5.0: M2.5 local reviewer

M2.5 adds a local-only FastAPI review app for auditing question targets and form
annotations. See [the reviewer guide](docs/m2.5.md).

```bash
.venv/bin/form-analyzer m2-gate --seeds 0
.venv/bin/form-analyzer review serve
# Open http://127.0.0.1:8765
```

The queue includes filters and progress tracking. Record pages show the poem,
question, target distribution, constraint evidence, and decision history. The
reviewer dropdown defaults to **Doug**, with **Other…** for alternate names;
customize it with `--reviewer` or `--reviewer-options`. Use `--blind` to hide
analyzer answers until reviewers form an initial judgment.

Source annotations are never rewritten. Decisions are appended to
`data/reviews/m2/decisions.jsonl` with locking, atomic writes, backups, reviewer
identity, timestamps, and analyzer versions. `m2-gate` reads the latest decision
per record, so UI approvals advance M2 without manual JSONL edits. Non-loopback
hosts are rejected; use SSH tunneling for a droplet.

## Version 0.6.0: M3 first model

M3 adds the DeBERTa-v3-small training pipeline, option-marker collation,
soft-target losses, held-out evaluation, checkpoints, and per-type temperature
scaling. See [M3 first model](docs/m3.md).

```bash
uv run form-analyzer m3-smoke --device cuda --output-dir checkpoints/m3-smoke
uv run form-analyzer m3-train configs/m3-small.json
```

The smoke command runs two real optimizer steps and writes
`best_model/option_head.pt`, tokenizer files, a summary, and calibration data.
Each run gets a unique timestamped directory containing its effective config,
Git/environment metadata, and a `COMPLETED` success marker. `checkpoints/` is
ignored by Git; the returned summary's `run_dir` identifies the artifact path.
The included full configuration remains fixture-scale; it is not yet the
outline's eventual 200k-example training run or M4 real-poem evaluation.

## M4 real-poem gate

M4 adds objective real-poem questions, alternative-parse soft targets,
poem-disjoint train/calibration/test splits, checkpoint fine-tuning, batched
inference, calibration-shift analysis, and complete evaluation logs:

```bash
uv run form-analyzer m4-train configs/m4-real.json
```

PoeTree remains a hard data gate: its English archive is CC BY-SA 4.0, but
source-level underlying rights must also be reviewed. No real-poem metrics are
claimed until that manifest and the evaluation gates pass. See
[M4 real poems](docs/m4.md) and [data sources](docs/data-sources.md).

## M5 specification proposer

M5 adds deterministic form-spec mutation/crossover, structural feasibility
checks, objective scoring hooks, lineage, novelty, and diversity-ranked
shortlists. It does not instantiate skeletons or generate poems:

```bash
uv run form-analyzer m5-propose configs/m5-small.json
```

The small run writes `reports/m5/shortlist.json`. Its structural score is not a
trained M4 model score or a judgment of poetic quality. See
[M5 specification-only proposer](docs/m5.md).

## Checkpoint status

- **M1:** PASS — 9/9 positive instances and 21/21 intended near-miss detections.
- **M2:** PASS — 89 questions and 7/7 intended target changes, with all 12
  refreshed review records approved.
- **M3:** Fixture training complete; this is not real-poem evidence.
- **M4:** BLOCKED pending PoeTree source-level rights review; no real metrics
  are claimed.
- **M5:** Structural shortlist ready; M4 model scoring remains unavailable.

See `reports/m1/report.md` and `reports/m2/report.md`.

## Version 0.4.0: M2 questions and baselines

Version 0.4.0 adds deterministic `noul`, `choice`, and `score` questions with
soft targets, baseline metrics, and an OpenAI-compatible droplet client. See
[M2 questions and baselines](docs/m2.md).

```bash
.venv/bin/form-analyzer m2-generate iambic_quatrain --seed 42 --near-misses
.venv/bin/form-analyzer m2-gate --seeds 0 --output-dir reports/m2
# After configuring an OpenAI-compatible droplet:
.venv/bin/form-analyzer m2-gate --seeds 0 --llm --output-dir reports/m2
```

The machine gate checks intended target changes for every near-miss. M2 remains
`machine_passed_review_pending` until the small sample in
`data/reviews/m2/review_sample.jsonl` is actually reviewed and every record is
marked `agree`.

## Version 0.3.0: future data and M1

Version 0.3.0 adds versioned annotation bundles and the first generative
milestone. See [M1 grammar and realizers](docs/m1.md) and
[the future annotation schema](data/annotations/SCHEMA.md).

```bash
# Validate/evaluate every current or future annotation bundle
.venv/bin/form-analyzer evaluate-annotations data/annotations \
  --output-dir reports/annotations/v0

# Realize a built-in or custom JSON form spec
.venv/bin/form-analyzer realize rhymed_quatrain --seed 42 --near-misses --analyze
.venv/bin/form-analyzer realize path/to/spec.json --seed 42

# Require every positive to match and every near-miss to fail as intended
.venv/bin/form-analyzer m1-gate --seeds 0,1,2 --output-dir reports/m1
```

New annotation directories under `data/annotations*/` are discovered by the
repository tests. Their source/license provenance, review status, and expected
form outcomes are checked automatically; expected disagreements remain in the
report rather than being forced to pass. Synthetic gate fixtures are not human
validation data.

## Version 0.2.0 programming improvements

Version 0.2.0 adds configurable fixes without requiring new annotations:

- explicit `repetition` evidence for repeated end words;
- a configurable slant-nucleus ceiling and nucleus/coda distances on links;
- hybrid rhyme grouping: strong perfect/repetition groups plus weak merges that
  require complete cross-group evidence (strict complete-link is also available);
- pattern-deduplicated, foot/length-diverse meter alternatives;
- optional poem-level meter consensus;
- `hard`, `soft`, and `abstain` label statuses;
- poem-wide global rhyme, exact/near line repetitions, refrains, and closing repetitions;
- explicit villanelle, pantoum, sestina, and Shakespearean-sonnet checks;
- deterministic development/validation poem splits and regression comparison reports.

Use `--help` on either evaluation command for all options. To reproduce the old
rhyme behavior, use `--no-repetition --no-slant-nucleus-cap
--rhyme-grouping transitive`. Use `--no-poem-meter` for independent line
selection. `scripts/compare_m0_reports.py` reports metric deltas and fixed,
introduced, or changed disagreements between two runs.

## Current pinned baseline

The complete [version 0.1.0 M0 agreement report](reports/m0/baseline/report.md)
and JSONL logs are preserved in the working tree. New experiments are written
under `reports/experiments/` instead of overwriting that baseline. Summary JSON
and regression metrics are versioned; generated JSONL disagreement logs are
kept locally and can be reproduced with the evaluation commands.

| Evaluation | Main results | Coverage |
| --- | --- | --- |
| Haider: 62 poems, 1,212 valid lines | 56.93% exact best-parse accuracy; 66.17% retained-alternative coverage; 92.00% position accuracy on length-matched lines | 99.51%; 0 analyzer errors; 6 unannotated non-verse lines |
| Chicago: 1,322 poems, 11,597 valid stanzas | 47.27% exact scheme accuracy; 61.62% pairwise precision; 85.15% pairwise recall; 71.50% pairwise F1 | 99.82%; 0 analyzer errors; 21 invalid gold records; 1 documented sanitation warning |

These are baselines for improving the oracle, not quality thresholds. Haider
alternatives recover 112 lines beyond the best parse. In the Chicago
disagreement logs, 25,028 false positives are direct slant links, making slant
acceptance the first review target before M1.

## Version 0.2.0 validation summary

The [experiment protocol and comparisons](docs/experiments.md) preserve both
sides of the trade-offs. On Chicago validation, hybrid improves pair precision
from 65.91% to 78.11% and F1 from 74.41% to 77.92%, but exact schemes decrease
from 47.71% to 41.14%. It expands hard-label coverage from 16.29% to 18.28%;
the baseline's smaller hard subset remains slightly more accurate. Hybrid is
therefore the default for precision-sensitive labeling, not an exact-scheme
winner. On Haider validation, independent selection remains the default because
poem consensus did not reproduce its development-wide exact/foot-type gains.

The combined [validation report](reports/experiments/validation/report.md) and
regression summaries are versioned. Generated JSONL logs remain reproducible
locally.

## Tests

```bash
.venv/bin/python -m pytest
```

## Source layout

```text
src/form_model/
  analyzer.py          Prosodic/CMUdict orchestration
  models.py            Serializable form-record dataclasses
  poem.py              Plain-text line/stanza parsing
  pronunciation.py     CMUdict, stress, and ARPABET rime primitives
  rhyme.py             Rhyme groups, schemes, and pair comparisons
  form_specs.py        Evidence-producing whole-poem form specifications
  annotations.py       Versioned future-data bundles and evaluation
  grammar.py           Generative form language and independent checks
  realizer.py          CMUdict/Prosodic realizer and single-constraint mutations
  m1.py                Executable M1 gate and realization output
  questions.py         Typed questions and soft target distributions
  baselines.py         Analyzer, uniform, and droplet LLM baselines
  m2.py                M2 generation, baseline, and review gate
  m3_data.py           Option/phonetic collation and holdout splits
  m3_model.py          DeBERTa option classifier, loss, and calibration
  m3_train.py          Optimizer, checkpoints, and held-out evaluation
  m3.py                Smoke and config-driven training commands
  reviews.py           Stable records and atomic append-only decisions
  review_app.py        Local M2.5 FastAPI reviewer
  splits.py            Deterministic poem-level development/validation splits
  evaluation.py        Gold agreement metrics and disagreement logs
  datasets/            Haider TEI and Chicago raw readers
  resources/cmudict/   Pinned upstream dictionary and its license
scripts/
  fetch_m0_data.py     Pinned sparse corpus downloads
  render_m0_report.py   Markdown overview of both evaluations
  compare_m0_reports.py Fixed/introduced/changed disagreement comparison
  evaluate_annotations.py Future-bundle evaluation without the CLI
  compare_annotation_reports.py Future-data outcome regression comparison
docs/
  form-record.md
  data-sources.md
tests/
```

## Important boundaries

Alternative-parse weights are not calibrated probabilities. Rhyme and meter
labels inherit analyzer and historical-pronunciation errors. The Haider report
separates exact best-parse accuracy from alternative coverage, and the Chicago
report separates exact scheme matches from pairwise rhyme precision/recall.
These are diagnostics for improving the symbolic oracle before M1, not claims
about poetic merit.
