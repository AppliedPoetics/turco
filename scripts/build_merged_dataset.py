#!/usr/bin/env python3
"""Merge PoeTree English and Gutenberg Poetry into Turco real-poem JSONL."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GUTENBERG_URL = "https://static.decontextualize.com/gutenberg-poetry-v001.ndjson.gz"
POETREE_ORIGIN = "PoeTree English"
GUTENBERG_ORIGIN = "Gutenberg Poetry Corpus"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_gutenberg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        with (
            urllib.request.urlopen(GUTENBERG_URL, timeout=60) as response,
            temporary.open("wb") as output,
        ):
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def normalized_text(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def text_digest(text: str) -> str:
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()


def poetree_text(record: dict[str, Any]) -> str:
    """Restore plain text, inserting a blank line whenever the stanza changes."""
    output: list[str] = []
    previous_stanza: Any = None
    for index, line in enumerate(record["body"]):
        text = line["text"].strip()
        if not text:
            continue
        stanza = line.get("stanza_id")
        if index and stanza != previous_stanza:
            output.append("")
        output.append(text)
        previous_stanza = stanza
    return "\n".join(output)


def read_poetree(
    path: Path, *, keep_marked_duplicates: bool
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".json"))
        for name in names:
            record = json.loads(archive.read(name))
            duplicate_of = record.get("duplicate")
            if duplicate_of is not False and not keep_marked_duplicates:
                yield (
                    {},
                    {
                        "origin": POETREE_ORIGIN,
                        "marked_duplicates_skipped": 1,
                    },
                )
                continue
            text = poetree_text(record)
            if not text:
                yield {}, {"origin": POETREE_ORIGIN, "empty_records_skipped": 1}
                continue
            author = record.get("author") or {}
            if isinstance(author, list):
                author_name: str | list[str] | None = [
                    item.get("name", "") if isinstance(item, dict) else str(item)
                    for item in author
                ]
            elif isinstance(author, dict):
                author_name = author.get("name")
            else:
                author_name = str(author)
            book = record.get("source") or {}
            source = {
                "origin": POETREE_ORIGIN,
                "license": "CC-BY-SA-4.0",
                "record_kind": "poem",
                "source_id": record["id"],
                "archive_path": name,
                "title": record.get("title"),
                "author": author_name,
                "source_title": book.get("title"),
                "source_corpus": book.get("corpus"),
                "segmentation": "original poem and stanza boundaries",
            }
            if duplicate_of is not False:
                source["duplicate_of"] = duplicate_of
            row = {
                "id": f"poetree:{record['id']}",
                "text": text,
                "form_group": "real_poem",
                "source": source,
            }
            stats = {
                "origin": POETREE_ORIGIN,
                "records_seen": 1,
                "lines": len(text.splitlines()),
                "stanzas": len({line.get("stanza_id") for line in record["body"]}),
                "characters": len(text),
            }
            yield row, stats


def gutenberg_excerpts(
    path: Path, excerpt_lines: int
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Make bounded, non-overlapping excerpts without crossing Gutenberg IDs."""
    buffer: list[str] = []
    current_gid: str | None = None
    excerpt_index = 0
    excerpt_start = 0
    book_line = 0

    def flush() -> tuple[dict[str, Any], dict[str, Any]] | None:
        nonlocal buffer, excerpt_index, excerpt_start
        if not buffer or current_gid is None:
            return None
        text = "\n".join(buffer)
        row = {
            "id": f"gutenberg:{current_gid}:{excerpt_index:05d}",
            "text": text,
            "form_group": "real_poem",
            "source": {
                "origin": GUTENBERG_ORIGIN,
                "license": "CC0-1.0",
                "record_kind": "excerpt",
                "gid": current_gid,
                "excerpt_index": excerpt_index,
                "source_line_start": excerpt_start + 1,
                "source_line_end": excerpt_start + len(buffer),
                "segmentation": (
                    f"sequential non-overlapping {excerpt_lines}-line excerpts; "
                    "not original poem or stanza boundaries"
                ),
            },
        }
        stats = {
            "origin": GUTENBERG_ORIGIN,
            "records_seen": 1,
            "lines": len(buffer),
            "characters": len(text),
        }
        excerpt_index += 1
        excerpt_start += len(buffer)
        buffer = []
        return row, stats

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            value = json.loads(raw_line)
            line = value["s"].strip()
            gid = str(value["gid"])
            if not line:
                continue
            if current_gid is not None and gid != current_gid:
                result = flush()
                if result:
                    yield result
                stats = {
                    "origin": GUTENBERG_ORIGIN,
                    "gutenberg_books": 1,
                    "gutenberg_book_lines": book_line,
                }
                yield {}, stats
                book_line = 0
                excerpt_index = 0
                excerpt_start = 0
            current_gid = gid
            buffer.append(line)
            book_line += 1
            if len(buffer) == excerpt_lines:
                result = flush()
                if result:
                    yield result
        result = flush()
        if result:
            yield result
        if current_gid is not None:
            yield (
                {},
                {
                    "origin": GUTENBERG_ORIGIN,
                    "gutenberg_books": 1,
                    "gutenberg_book_lines": book_line,
                },
            )


def build(args: argparse.Namespace) -> dict[str, Any]:
    if args.download and not args.gutenberg.exists():
        print(f"Downloading {GUTENBERG_URL}", flush=True)
        fetch_gutenberg(args.gutenberg)
    for path in (args.poetree, args.gutenberg):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.excerpt_lines < 1:
        raise ValueError("--excerpt-lines must be positive")

    counts: Counter[str] = Counter()
    seen_texts: set[str] = set()
    temporary = args.output.with_name(args.output.name + ".tmp")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    sources = (
        read_poetree(args.poetree, keep_marked_duplicates=args.keep_poetree_duplicates),
        gutenberg_excerpts(args.gutenberg, args.excerpt_lines),
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            for source in sources:
                for row, stats in source:
                    counts.update(
                        {
                            key: value
                            for key, value in stats.items()
                            if key
                            not in {
                                "origin",
                                "records_seen",
                                "lines",
                                "stanzas",
                                "characters",
                            }
                        }
                    )
                    if not row:
                        continue
                    origin = row["source"]["origin"]
                    counts[f"{origin}_records_seen"] += 1
                    digest = text_digest(row["text"])
                    if digest in seen_texts:
                        counts[f"{origin}_exact_duplicates_skipped"] += 1
                        continue
                    seen_texts.add(digest)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[f"{origin}_records_written"] += 1
                    counts[f"{origin}_lines_written"] += stats["lines"]
                    counts[f"{origin}_characters_written"] += stats["characters"]
                    counts[f"{origin}_stanzas_written"] += stats.get("stanzas", 0)
                    counts["records_written"] += 1
                    counts["lines_written"] += stats["lines"]
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)

    manifest = {
        "schema": "turco-real-poem-input-1.0.0",
        "created_at": datetime.now(UTC).isoformat(),
        "output": str(args.output),
        "output_bytes": args.output.stat().st_size,
        "output_sha256": sha256_file(args.output),
        "records_written": counts["records_written"],
        "format": {
            "id": "stable source-prefixed identifier",
            "text": "plain-text poem or excerpt with newlines",
            "form_group": "real_poem (split metadata, not a form label)",
            "source": "provenance, license, and segmentation metadata",
        },
        "sources": {
            "poetree": {
                "path": str(args.poetree),
                "sha256": sha256_file(args.poetree),
                "license": "CC-BY-SA-4.0",
                "origin": POETREE_ORIGIN,
                "marked_duplicates_retained": args.keep_poetree_duplicates,
                "records_seen": counts[f"{POETREE_ORIGIN}_records_seen"]
                + counts["marked_duplicates_skipped"]
                + counts["empty_records_skipped"],
                "records_written": counts[f"{POETREE_ORIGIN}_records_written"],
                "lines_written": counts[f"{POETREE_ORIGIN}_lines_written"],
                "exact_duplicates_skipped": counts[
                    f"{POETREE_ORIGIN}_exact_duplicates_skipped"
                ],
            },
            "gutenberg": {
                "path": str(args.gutenberg),
                "url": GUTENBERG_URL,
                "sha256": sha256_file(args.gutenberg),
                "license": "CC0-1.0",
                "origin": GUTENBERG_ORIGIN,
                "excerpt_lines": args.excerpt_lines,
                "gutenberg_books": counts["gutenberg_books"],
                "gutenberg_lines": counts["gutenberg_book_lines"],
                "records_seen": counts[f"{GUTENBERG_ORIGIN}_records_seen"],
                "records_written": counts[f"{GUTENBERG_ORIGIN}_records_written"],
                "lines_written": counts[f"{GUTENBERG_ORIGIN}_lines_written"],
                "exact_duplicates_skipped": counts[
                    f"{GUTENBERG_ORIGIN}_exact_duplicates_skipped"
                ],
            },
        },
        "counts": dict(sorted(counts.items())),
        "notes": [
            "PoeTree poem and stanza boundaries are preserved.",
            (
                "PoeTree records whose duplicate field names a canonical record "
                "are excluded by default."
            ),
            (
                "Exact whole-record text duplicates are excluded; cross-source "
                "line-level overlap is not removed."
            ),
            (
                "Gutenberg excerpts do not cross book IDs, but their boundaries "
                "are mechanical rather than original poem boundaries."
            ),
            (
                "The combined dataset is subject to PoeTree's CC BY-SA 4.0 "
                "share-alike terms."
            ),
            (
                "Long records may be truncated by Turco configurations with "
                "small max_length values."
            ),
        ],
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--poetree",
        type=Path,
        required=True,
        help="PoeTree English en.zip, stored outside the repository",
    )
    parser.add_argument(
        "--gutenberg",
        type=Path,
        required=True,
        help="Gutenberg v001 NDJSON.GZ path, stored outside the repository",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Merged real-poem JSONL path, stored outside the repository",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Manifest path (default: OUTPUT with .manifest.json appended)",
    )
    parser.add_argument("--excerpt-lines", type=int, default=16)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--keep-poetree-duplicates", action="store_true")
    args = parser.parse_args()
    if args.manifest is None:
        args.manifest = args.output.with_name(args.output.name + ".manifest.json")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = build(args)
    print(
        json.dumps(
            {
                "output": manifest["output"],
                "output_bytes": manifest["output_bytes"],
                "output_sha256": manifest["output_sha256"],
                "records_written": manifest["records_written"],
                "poetree_records": manifest["sources"]["poetree"]["records_written"],
                "gutenberg_records": manifest["sources"]["gutenberg"][
                    "records_written"
                ],
                "gutenberg_lines": manifest["sources"]["gutenberg"]["gutenberg_lines"],
                "marked_duplicates_skipped": manifest["counts"].get(
                    "marked_duplicates_skipped", 0
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
