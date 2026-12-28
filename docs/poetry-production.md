# External poetry data and streaming production builds

The PoeTree/Gutenberg inputs and their generated datasets are too large for the
Git repository. Keep both inputs and outputs in an external data directory.
The `.gitignore` rules are only a safety net; external storage is the normal
layout.

The two scripts below **build data only**. They do not initialize a model or run
training.

## 1. Merge the real-poem sources

Supply the English PoeTree archive (`en.zip`) from
[Zenodo](https://zenodo.org/records/17414036). The script can download the
official Gutenberg Poetry Corpus v001 archive when `--download` is present and
the destination is missing.

```bash
export POETRY_DATA=/path/to/external/poetry-data

uv run python scripts/build_merged_dataset.py \
  --poetree "$POETRY_DATA/en.zip" \
  --gutenberg "$POETRY_DATA/gutenberg-poetry-v001.ndjson.gz" \
  --output "$POETRY_DATA/turco-poems.jsonl" \
  --manifest "$POETRY_DATA/turco-poems.manifest.json" \
  --download
```

Defaults and policies:

- Gutenberg lines become non-overlapping excerpts of at most 16 lines and never
  cross a Gutenberg book ID. Change this with `--excerpt-lines`.
- These are mechanical excerpts, not recovered original poem/stanza boundaries.
- PoeTree poem and stanza boundaries are preserved.
- PoeTree records whose `duplicate` field names a canonical record are omitted.
  Use `--keep-poetree-duplicates` to retain them.
- Exact whole-record text duplicates are omitted; cross-source line-level
  overlap is not removed.
- Every row has the `id`, `text`, `form_group`, and `source` fields accepted by
  `form-analyzer dataset build --poems`.
- The manifest records source and output SHA-256 hashes, counts, licensing, and
  segmentation notes.

The reference build contains 227,741 rows and is approximately 282 MB. PoeTree
English is CC BY-SA 4.0; Gutenberg Poetry Corpus is CC0. The merged data retains
per-record provenance and is subject to PoeTree's share-alike terms.

## 2. Build the full frozen training dataset

```bash
uv run python scripts/build_production_dataset.py \
  --poems "$POETRY_DATA/turco-poems.jsonl" \
  --output "$POETRY_DATA/turco-form-v1" \
  --workers 8
```

The fixture configuration defaults to `configs/fixtures.json`; override it with
`--fixtures`. Select workers according to CPU and RAM. Each worker imports its
own analyzer, and the complete Prosodic analysis is CPU-intensive.

The streaming builder uses the same analyzer, question generator, identifiers,
and split assignments as `form_analyzer.dataset.build_dataset`. Unlike the
in-memory builder, it writes worker shards incrementally. Output order is the
synthetic fixtures followed by deterministic strided worker shards; training
already shuffles examples.

The resulting directory contains:

```text
training.jsonl   # Frozen examples consumed by form-analyzer train
manifest.json   # Schema, coverage, split, provenance, and output hash
skipped.jsonl   # Analyzer/generation skips and errors
review.jsonl    # Pending review sample
run.json        # Exact build configuration and resume ID
```

The initial canonical rows equal `training.jsonl`. A second multi-gigabyte
`canonical.jsonl` copy is deliberately omitted. Create that copy and add
`files.canonical` to the manifest before running a paraphrase workflow; ordinary
frozen-dataset loading and training require only `training.jsonl` and
`manifest.json`.

### Resume and test a build

Rerun the same command to reuse completed worker shards. Resume identity covers
input and fixture content, worker count, holdouts, and generator/builder
versions, not absolute input paths. Incomplete shards are rebuilt. A final
output directory is never overwritten.

Use a new output directory when changing worker count, fixtures, holdouts, or
input content. For a small end-to-end test, add `--max-records 16` and use a
different output path.

The default holdouts match `train-small`. Override them when needed:

```bash
  --holdout-forms refrain_octave \
  --holdout-operators 'repetition,rhyme;stress,syllable_count'
```

All rows produced by `build_merged_dataset.py` currently have
`form_group: real_poem`. Therefore the default named-form holdout contains the
synthetic `refrain_octave` fixture rather than a sample of held-out real poems.
Supply appropriate real-poem groups and holdout settings if natural-poem
validation is required.

### Storage and training caveats

The reference input can generate roughly 13.4 million examples before analyzer
skips/errors. A benchmark projects approximately 29 GB for `training.jsonl`.
Reserve at least 50 GB, preferably 75 GB, for final files and temporary shards.
Actual size and runtime depend on analyzer outcomes and worker count.

Building the data does not make every training configuration suitable for it.
In particular, review poem token lengths, inline phonetic expansion, and the
large named-form choice-option prefixes before selecting `max_length` or a
training configuration.
