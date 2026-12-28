# Turco: the Applied Poetics formalism model

Turco is a structural reader for poetry and a laboratory for inventing poetic
forms. It answers questions with probabilities and evidence; it does not write
poems or train on subjective judgments of merit.

The project is named for [Lewis Turco](https://www.poetryfoundation.org/poets/lewis-turco).
It is informed by *The Book of Forms*, by the value of poets doing the hard
creative work themselves, and by research interfaces that provide assistance
without substituting for creation.

## Principles

- **Answers need evidence.** Preserve alternative parses, provenance,
  calibration data, and disagreements—not just a winning label.
- **Objective training only.** Analyzer-derived labels may be soft; subjective
  criteria belong to users at inference time, not in training targets.
- **Real poems require care.** Respect licensing, underlying rights, and
  poem-level evaluation splits.
- **Poets make the judgments.** Software checks structure and diversity; poets
  decide whether a proposed form is worth pursuing.

Model generation, training, and inference code lives in this repository. Hosted
service and deployment changes belong to the separate
`turco.appliedpoetics.org` repository.

## Setup

Python 3.12 is recommended:

```bash
uv python install 3.12
uv sync --python 3.12 --extra dev
```

Prosodic uses eSpeak for words missing from its dictionary. On Debian/Ubuntu:

```bash
sudo apt-get install espeak-ng libespeak-ng1 libespeak-ng-dev
```

## Core pipeline

### 1. Analyze a poem

Blank lines delimit stanzas. Analysis is local and does not call an LLM.

```bash
uv run form-analyzer analyze poem.txt --forms all --output poem.form.json
cat poem.txt | uv run form-analyzer analyze - --forms all
```

The form record contains meter, rhyme, repetition, and named-form constraint
evidence. `match` means every explicit constraint passed; `candidate` means
some evidence is unavailable, not that the form matched.

Inspect analyzer and realizer capabilities with:

```bash
uv run form-analyzer forms
```

### 2. Build a frozen dataset

```bash
uv run form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --output data/form-v1

uv run form-analyzer dataset show data/form-v1
```

This offline command writes canonical questions, exact training examples, a
coverage manifest, review samples, and skipped-label diagnostics. The manifest
reports positive and negative examples for every named form and warns about
zero-positive coverage and empty splits.

Include licensed real poems as JSONL:

```json
{"id":"poem-001","text":"First line\nSecond line","form_group":"pantoum","source":{"origin":"Licensed collection","license":"CC0-1.0"}}
```

```bash
uv run form-analyzer dataset build \
  --fixtures configs/fixtures.json \
  --poems licensed-poems.jsonl \
  --output data/form-v2
```

For the external PoeTree/Gutenberg merge and resumable streaming production
builder, see [the poetry production guide](docs/poetry-production.md). Large
inputs and generated datasets are intentionally stored outside Git.

LLM paraphrasing is optional and explicit:

```bash
export FORM_MODEL_LLM_BASE_URL="http://localhost:8000/v1"
export FORM_MODEL_LLM_MODEL="your-open-weights-model-id"
export FORM_MODEL_LLM_API_KEY="optional-key"

uv run form-analyzer dataset paraphrase data/form-v2 --variants 2
```

Only question text comes from the LLM. Canonical labels, options, poem text, and
split assignments remain generator-owned.

### 3. Build and train together

```bash
uv run form-analyzer pipeline run configs/train-small.json \
  --fixtures configs/fixtures.json \
  --poems licensed-poems.jsonl \
  --data data/form-run-v1 \
  --output-dir checkpoints/form-small
```

The dataset destination must be new. Training reads the exact frozen artifact
just created and writes `pipeline-summary.json` beside the checkpoint. Add
`--paraphrase` only after configuring the paraphrase LLM, or `--smoke` for two
optimizer steps.

The operations can also run independently:

```bash
uv run form-analyzer train configs/train-small.json --data data/form-v2

uv run form-analyzer train configs/train-smoke.json \
  --data data/form-v2 \
  --smoke --device cuda --output-dir checkpoints/form-smoke
```

Training never regenerates data or invokes the paraphraser.

### 4. Ask a trained model

```bash
uv run form-analyzer ask poem.txt "Can you tell what kind of poem this is?" \
  --checkpoint checkpoints/form-small/best_model
```

Form-identification wording receives registry-backed form options plus `none`.
Other questions require explicit choices because the model is an option
classifier:

```bash
uv run form-analyzer ask poem.txt "Is this poem fourteen lines long?" \
  --checkpoint checkpoints/form-small/best_model \
  --options true,false
```

`analyze` is symbolic analysis; `ask` is neural inference. Neither invokes the
other implicitly.

## Real-poem training

The rights-reviewed PoeTree path supports local archive ingestion, objective
question preparation, memory-bounded partitioned training, real-poem temperature
calibration, and complete evaluation artifacts:

```bash
uv run form-analyzer ingest-poems data/sources/en.zip \
  --config configs/poetree-en.json \
  --rights data/sources/poetree-rights.json \
  --output-dir data/sources/poetree-real

uv run form-analyzer prepare-real-poems \
  data/sources/poetree-real/accepted.jsonl \
  --output-dir data/sources/poetree-real

uv run form-analyzer train-real-poems configs/real-small.json
```

No archive is downloaded automatically. Rights and provenance checks are
required. See [real-poem training](docs/real-poems.md) for the license contract,
streaming partitions, evaluation outputs, and known data gaps.

## Form proposals

The proposer searches feasible form specifications without writing poems or
instantiating skeletons:

```bash
uv run form-analyzer propose-forms configs/propose-small.json
uv run form-analyzer score-proposals configs/propose-full.json
```

The first command uses deterministic structural scoring. The second adds a
real-poem model scorer over held-out analyzer labels. Both retain feasibility,
lineage, novelty, diversity, and scoring evidence. See
[the proposer guide](docs/proposals.md).

## Everyday commands

| Task | Command |
| --- | --- |
| Inspect form capabilities | `form-analyzer forms` |
| Analyze structure | `form-analyzer analyze POEM --forms all` |
| Build canonical data offline | `form-analyzer dataset build --output DATASET` |
| Inspect coverage | `form-analyzer dataset show DATASET` |
| Review data | `form-analyzer review serve --dataset DATASET` |
| Train frozen data | `form-analyzer train CONFIG --data DATASET` |
| Build and train | `form-analyzer pipeline run CONFIG --data DATASET` |
| Ingest licensed poems | `form-analyzer ingest-poems ...` |
| Train on real poems | `form-analyzer train-real-poems CONFIG` |
| Propose forms | `form-analyzer propose-forms CONFIG` |
| Score proposals | `form-analyzer score-proposals CONFIG` |
| Neural inference | `form-analyzer ask POEM QUESTION --checkpoint MODEL` |

Direct `generate-questions`, `validate-generation`, and `validate-realizers`
operations are also available.

## Documentation

- [Current architecture](docs/architecture.md)
- [Dataset artifacts](docs/datasets.md)
- [Question generation](docs/generation.md)
- [Training](docs/training.md)
- [Real-poem training](docs/real-poems.md)
- [Form proposals](docs/proposals.md)
- [Neural inference](docs/inference.md)
- [Grammar and realizers](docs/realizers.md)
- [Human review](docs/reviewing.md)
- [Analyzer evaluation](docs/experiments.md)
- [Lexical solver interface](docs/interface.md)

## Reproduce analyzer evaluation

```bash
uv run python scripts/fetch_corpora.py
uv run form-analyzer evaluate-haider data/sources/haider
uv run form-analyzer evaluate-chicago data/sources/chicago
```

The preserved baseline reports 56.93% exact best-parse accuracy on Haider and
47.27% exact scheme accuracy on Chicago. These are analyzer diagnostics, not
quality thresholds or evidence of poetic merit.

## Tests

```bash
uv run python -m pytest
```

## Important boundaries

Analyzer errors can become training labels. Synthetic-to-real calibration shift,
class imbalance, generator artifacts, and LLM paraphrase errors require separate
evaluation. Alternative-parse weights are not calibrated probabilities.
Structural coherence and proposal detectability are not poetic quality.
