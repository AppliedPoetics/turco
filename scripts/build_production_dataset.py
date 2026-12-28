#!/usr/bin/env python3
"""Build a full Turco frozen dataset with streaming, resumable worker shards.

This is a data-only replacement for form_model.dataset.build_dataset for inputs
whose generated questions will not fit in memory. It uses the same analyzer,
question generator, identifiers, and split assignments, but writes each shard
as it is produced. Completed shards are reused on restart.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
import traceback
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from form_model import __version__
from form_model.dataset import DATASET_SCHEMA_VERSION
from form_model.registry import named_form_names

SCHEMA_VERSION = DATASET_SCHEMA_VERSION
BUILDER_VERSION = "1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOLDOUT_FORMS = ("refrain_octave",)
DEFAULT_HOLDOUT_OPERATORS = (("repetition", "rhyme"),)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def empty_stats() -> dict[str, Any]:
    return {
        "examples": 0,
        "input_poems": 0,
        "poem_ids": set(),
        "question_types": Counter(),
        "source_kinds": Counter(),
        "origins": Counter(),
        "named_forms": {
            name: {"matching": 0, "positive": 0, "negative": 0}
            for name in named_form_names()
        },
        "splits": {
            "held_out_forms": {
                "train_examples": 0,
                "validation_examples": 0,
                "train_poems": set(),
                "validation_poems": set(),
            },
            "held_out_operator_combinations": {
                "train_examples": 0,
                "validation_examples": 0,
                "train_poems": set(),
                "validation_poems": set(),
            },
        },
        "skipped": Counter(),
        "review_candidates": [],
    }


def review_candidate(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return row["source"]["example_id"], row


def update_stats(stats: dict[str, Any], row: dict[str, Any]) -> None:
    source = row["source"]
    question = row["question"]
    stats["examples"] += 1
    stats["poem_ids"].add(source["poem_id"])
    stats["question_types"][question["type"]] += 1
    stats["source_kinds"][source.get("source_kind", "unknown")] += 1
    provenance = source.get("provenance") or {}
    if origin := provenance.get("origin"):
        stats["origins"][origin] += 1
    for name, counts in stats["named_forms"].items():
        if question["key"] == f"named_form_{name}":
            counts["matching"] += 1
            counts["positive"] += row["target"].get("true", 0) > 0
            counts["negative"] += row["target"].get("false", 0) > 0
    for key, split in stats["splits"].items():
        assignment = source["splits"][key]
        split[f"{assignment}_examples"] += 1
        split[f"{assignment}_poems"].add(source["poem_id"])
    candidates = stats["review_candidates"]
    candidate = review_candidate(row)
    if len(candidates) < 12:
        candidates.append(candidate)
        candidates.sort(key=lambda item: item[0])
    elif candidate[0] < candidates[-1][0]:
        candidates[-1] = candidate
        candidates.sort(key=lambda item: item[0])


def merge_stats(total: dict[str, Any], part: dict[str, Any]) -> None:
    total["examples"] += part["examples"]
    total["input_poems"] += part.get("input_poems", 0)
    total["poem_ids"].update(part["poem_ids"])
    for key in ("question_types", "source_kinds", "origins", "skipped"):
        total[key].update(part[key])
    for name, counts in part["named_forms"].items():
        for key, value in counts.items():
            total["named_forms"][name][key] += value
    for key, split in part["splits"].items():
        for field in ("train_examples", "validation_examples"):
            total["splits"][key][field] += split[field]
        for field in ("train_poems", "validation_poems"):
            total["splits"][key][field].update(split[field])
    candidates = total["review_candidates"] + part["review_candidates"]
    total["review_candidates"] = sorted(candidates, key=lambda item: item[0])[:12]


def stats_to_json(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        **stats,
        "poem_ids": sorted(stats["poem_ids"]),
        "question_types": dict(stats["question_types"]),
        "source_kinds": dict(stats["source_kinds"]),
        "origins": dict(stats["origins"]),
        "splits": {
            key: {
                **split,
                "train_poems": sorted(split["train_poems"]),
                "validation_poems": sorted(split["validation_poems"]),
            }
            for key, split in stats["splits"].items()
        },
        "skipped": dict(stats["skipped"]),
    }


def stats_from_json(value: dict[str, Any]) -> dict[str, Any]:
    stats = empty_stats()
    for key in ("examples", "input_poems"):
        stats[key] = value.get(key, 0)
    stats["poem_ids"] = set(value["poem_ids"])
    for key in ("question_types", "source_kinds", "origins", "skipped"):
        stats[key] = Counter(value.get(key, {}))
    for name, counts in value["named_forms"].items():
        stats["named_forms"][name].update(counts)
    for key, split in value["splits"].items():
        for field in ("train_examples", "validation_examples"):
            stats["splits"][key][field] = split[field]
        for field in ("train_poems", "validation_poems"):
            stats["splits"][key][field] = set(split[field])
    stats["review_candidates"] = value["review_candidates"]
    return stats


def summary_counts(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "examples": stats["examples"],
        "poems": len(stats["poem_ids"]),
        "question_types": dict(sorted(stats["question_types"].items())),
        "source_kinds": dict(sorted(stats["source_kinds"].items())),
        "origins": dict(sorted(stats["origins"].items())),
        "named_forms": {
            name: {
                "positive": counts["positive"],
                "negative": counts["negative"],
                "coverage_warning": counts["positive"] == 0,
            }
            for name, counts in stats["named_forms"].items()
        },
    }


def split_summary(split: dict[str, Any], holdouts: Any) -> dict[str, Any]:
    return {
        "holdouts": holdouts,
        "train_examples": split["train_examples"],
        "validation_examples": split["validation_examples"],
        "train_poems": len(split["train_poems"]),
        "validation_poems": len(split["validation_poems"]),
    }


def process_real_poems(
    worker: int,
    workers: int,
    *,
    input_path: Path,
    parts: Path,
    run_id: str,
    max_records: int | None,
    holdout_forms: tuple[str, ...],
    holdout_operators: tuple[tuple[str, ...], ...],
) -> None:
    training_path = parts / f"worker-{worker:02d}.training.jsonl"
    skipped_path = parts / f"worker-{worker:02d}.skipped.jsonl"
    stats_path = parts / f"worker-{worker:02d}.stats.json"
    temporary_training = training_path.with_suffix(".part")
    temporary_skipped = skipped_path.with_suffix(".part")
    temporary_training.unlink(missing_ok=True)
    temporary_skipped.unlink(missing_ok=True)
    started = time.monotonic()
    try:
        from form_model.analyzer import FormAnalyzer
        from form_model.dataset import (
            _assign_splits,
            _identify,
            _poem_id,
            _real_operators,
        )
        from form_model.questions import QuestionGenerator

        analyzer = FormAnalyzer()
        generator = QuestionGenerator()
        stats = empty_stats()
        processed = 0
        with (
            input_path.open(encoding="utf-8") as source_file,
            temporary_training.open("w", encoding="utf-8", newline="\n") as training,
            temporary_skipped.open("w", encoding="utf-8", newline="\n") as skipped_file,
        ):
            for index, raw in enumerate(source_file):
                if max_records is not None and index >= max_records:
                    break
                if index % workers != worker:
                    continue
                row = json.loads(raw)
                stats["input_poems"] += 1
                text = row["text"]
                form_group = row.get("form_group") or row.get("form") or "real_poem"
                source = {
                    "spec": form_group,
                    "form_group": form_group,
                    "seed": int(row.get("seed", index)),
                    "kind": "real_poem",
                    "mutation": None,
                    "external_id": row.get("id"),
                }
                poem_skipped: list[dict[str, Any]] = []
                try:
                    record = analyzer.analyze(text)
                    extra = {
                        "source_kind": "real_poem",
                        "generator_spec": None,
                        "form_group": form_group,
                        "operators": _real_operators(record),
                        "provenance": row.get("source", {}),
                    }
                    generated = generator.generate_named_forms(
                        text,
                        record,
                        seed=source["seed"],
                        source=source,
                        named_forms=row.get("named_forms"),
                        skipped=poem_skipped,
                    )
                except Exception as error:  # noqa: BLE001 - record per-poem failures
                    failure = {
                        "question_key": None,
                        "reason": "generation_error",
                        "error": f"{type(error).__name__}: {error}",
                        "source": source,
                    }
                    skipped_file.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    stats["skipped"]["generation_error"] += 1
                    processed += 1
                    continue
                poem_id = _poem_id(text, source)
                identified = _identify(generated, poem_id, extra)
                assigned = _assign_splits(identified, holdout_forms, holdout_operators)
                for triple in assigned:
                    value = triple.to_dict()
                    training.write(json.dumps(value, ensure_ascii=False) + "\n")
                    update_stats(stats, value)
                for failure in poem_skipped:
                    failure["source"] = {
                        **failure["source"],
                        **extra,
                        "poem_id": poem_id,
                    }
                    skipped_file.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    stats["skipped"][failure["reason"]] += 1
                processed += 1
                if processed % 100 == 0:
                    elapsed = time.monotonic() - started
                    print(
                        f"[worker {worker}] {processed} poems, "
                        f"{stats['examples']} examples, {elapsed:.1f}s",
                        flush=True,
                    )
        os.replace(temporary_training, training_path)
        os.replace(temporary_skipped, skipped_path)
        payload = stats_to_json(stats)
        payload.update({"run_id": run_id, "worker": worker, "complete": True})
        stats_path.write_text(json.dumps(payload), encoding="utf-8")
        print(
            f"[worker {worker}] COMPLETE: {processed} poems, "
            f"{stats['examples']} examples in {time.monotonic() - started:.1f}s",
            flush=True,
        )
    except Exception:
        (parts / f"worker-{worker:02d}.error").write_text(traceback.format_exc())
        raise


def combine_files(sources: list[Path], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    with temporary.open("wb") as output:
        for source in sources:
            if not source.exists():
                continue
            with source.open("rb") as handle:
                shutil.copyfileobj(handle, output, length=16 * 1024 * 1024)
            source.unlink()
    os.replace(temporary, destination)


def _names(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _operator_combinations(value: str) -> tuple[tuple[str, ...], ...]:
    return tuple(
        _names(combination) for combination in value.split(";") if combination.strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--poems",
        type=Path,
        required=True,
        help="Merged real-poem JSONL, stored outside the repository",
    )
    parser.add_argument(
        "--fixtures", type=Path, default=REPO_ROOT / "configs" / "fixtures.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Frozen dataset directory, stored outside the repository",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--max-records", type=int, help="Optional input cap for a small build test"
    )
    parser.add_argument(
        "--holdout-forms",
        default=",".join(DEFAULT_HOLDOUT_FORMS),
        help="Comma-separated form groups assigned to validation",
    )
    parser.add_argument(
        "--holdout-operators",
        default=";".join(",".join(combo) for combo in DEFAULT_HOLDOUT_OPERATORS),
        help="Semicolon-separated operator combinations; commas join operators",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.max_records is not None and args.max_records < 1:
        raise ValueError("--max-records must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    holdout_forms = _names(args.holdout_forms)
    holdout_operators = _operator_combinations(args.holdout_operators)
    input_path = args.poems.resolve()
    output = args.output.resolve()
    build = output.with_name(f".{output.name}.build")
    parts = build / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    input_hash = sha256_file(input_path)
    run_config = {
        "input": str(input_path),
        "input_sha256": input_hash,
        "fixtures": str(args.fixtures.resolve()),
        "fixtures_value": json.loads(args.fixtures.read_text()),
        "workers": args.workers,
        "max_records": args.max_records,
        "holdout_forms": holdout_forms,
        "holdout_operators": holdout_operators,
        "generator_version": __version__,
        "builder_version": BUILDER_VERSION,
    }
    identity_keys = (
        "input_sha256",
        "fixtures_value",
        "workers",
        "max_records",
        "holdout_forms",
        "holdout_operators",
        "generator_version",
        "builder_version",
    )
    run_id = hashlib.sha256(
        json.dumps(
            {key: run_config[key] for key in identity_keys}, sort_keys=True
        ).encode()
    ).hexdigest()
    run_path = build / "run.json"
    if run_path.exists() and json.loads(run_path.read_text())["run_id"] != run_id:
        raise RuntimeError(f"Build configuration changed; use a new output: {build}")
    run_path.write_text(json.dumps({**run_config, "run_id": run_id}, indent=2))

    fixtures_root = build / "fixtures"
    if not all(
        (fixtures_root / name).exists()
        for name in ("manifest.json", "training.jsonl", "skipped.jsonl")
    ):
        from form_model.dataset import build_dataset

        if fixtures_root.exists():
            shutil.rmtree(fixtures_root)
        print("Building synthetic fixtures (data only)", flush=True)
        build_dataset(
            fixtures_root,
            fixtures=run_config["fixtures_value"],
            holdout_forms=holdout_forms,
            holdout_operators=holdout_operators,
        )

    processes = []
    for worker in range(args.workers):
        stats_path = parts / f"worker-{worker:02d}.stats.json"
        if stats_path.exists():
            value = json.loads(stats_path.read_text())
            if (
                value.get("run_id") == run_id
                and value.get("complete")
                and (parts / f"worker-{worker:02d}.training.jsonl").exists()
                and (parts / f"worker-{worker:02d}.skipped.jsonl").exists()
            ):
                print(f"[worker {worker}] reusing completed shard", flush=True)
                continue
        process = mp.get_context("spawn").Process(
            target=process_real_poems,
            args=(worker, args.workers),
            kwargs={
                "input_path": input_path,
                "parts": parts,
                "run_id": run_id,
                "max_records": args.max_records,
                "holdout_forms": holdout_forms,
                "holdout_operators": holdout_operators,
            },
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
    failed = [process.pid for process in processes if process.exitcode]
    if failed:
        raise RuntimeError(f"Worker processes failed: {failed}")

    total = empty_stats()
    fixture_stats = empty_stats()
    fixture_training = fixtures_root / "training.jsonl"
    with fixture_training.open(encoding="utf-8") as handle:
        for raw in handle:
            if raw.strip():
                update_stats(fixture_stats, json.loads(raw))
    fixture_manifest = json.loads((fixtures_root / "manifest.json").read_text())
    fixture_stats["skipped"].update(fixture_manifest.get("skipped", {}))
    merge_stats(total, fixture_stats)

    worker_training = []
    worker_skipped = []
    for worker in range(args.workers):
        stats_path = parts / f"worker-{worker:02d}.stats.json"
        value = json.loads(stats_path.read_text())
        if value.get("run_id") != run_id or not value.get("complete"):
            raise RuntimeError(f"Incomplete worker shard: {worker}")
        merge_stats(total, stats_from_json(value))
        worker_training.append(parts / f"worker-{worker:02d}.training.jsonl")
        worker_skipped.append(parts / f"worker-{worker:02d}.skipped.jsonl")

    print(f"Combining {total['examples']} frozen examples", flush=True)
    combine_files([fixture_training, *worker_training], build / "training.jsonl")
    combine_files(
        [fixtures_root / "skipped.jsonl", *worker_skipped], build / "skipped.jsonl"
    )
    candidates = sorted(total["review_candidates"], key=lambda item: item[0])[:12]
    with (build / "review.jsonl").open("w", encoding="utf-8") as review:
        for _, row in candidates:
            value = {
                **row,
                "review": {
                    "status": "pending",
                    "reviewer": None,
                    "notes": "Check the analyzer label and question meaning.",
                },
            }
            review.write(json.dumps(value, ensure_ascii=False) + "\n")

    summary = summary_counts(total)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "generator_version": f"{__version__}-streaming-production-{BUILDER_VERSION}",
        "canonical": copy.deepcopy(summary),
        "training": summary,
        "paraphrase": {"enabled": False, "variants": 0},
        "review_file": "review.jsonl",
        "skipped": dict(sorted(total["skipped"].items())),
        "splits": {
            "held_out_forms": split_summary(
                total["splits"]["held_out_forms"], list(holdout_forms)
            ),
            "held_out_operator_combinations": split_summary(
                total["splits"]["held_out_operator_combinations"],
                [list(combo) for combo in holdout_operators],
            ),
        },
        "files": {
            "training": "training.jsonl",
            "skipped": "skipped.jsonl",
        },
        "production": {
            "input": str(input_path),
            "input_sha256": input_hash,
            "input_records": total["input_poems"],
            "workers": args.workers,
            "max_records": args.max_records,
            "origins": dict(sorted(total["origins"].items())),
            "canonical_equals_training": True,
            "canonical_file_omitted": (
                "The canonical rows equal training.jsonl at build time; a second "
                "large copy is omitted. Recreate it by copying before paraphrasing."
            ),
            "ordering": "synthetic fixtures, then deterministic strided worker shards",
            "training_bytes": (build / "training.jsonl").stat().st_size,
            "training_sha256": sha256_file(build / "training.jsonl"),
        },
    }
    warnings = [
        f"No positive named-form examples for {name}."
        for name, counts in summary["named_forms"].items()
        if counts["coverage_warning"]
    ]
    for name, split in manifest["splits"].items():
        if not split["train_examples"] or not split["validation_examples"]:
            warnings.append(f"Split {name} has an empty train or validation partition.")
    manifest["warnings"] = warnings
    (build / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shutil.rmtree(fixtures_root)
    for path in parts.glob("worker-*.stats.json"):
        path.unlink()
    parts.rmdir()
    os.replace(build, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "examples": summary["examples"],
                "poems": summary["poems"],
                "training_bytes": manifest["production"]["training_bytes"],
                "training_sha256": manifest["production"]["training_sha256"],
                "skipped": manifest["skipped"],
                "warnings": warnings,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
