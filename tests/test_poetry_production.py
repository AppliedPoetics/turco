import argparse
import gzip
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

from test_form_specs import pantoum_record


def load_script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


merged_module = load_script("build_merged_dataset")
production_module = load_script("build_production_dataset")
build_merged = merged_module.build
combine_files = production_module.combine_files
process_real_poems = production_module.process_real_poems
stats_from_json = production_module.stats_from_json


def test_merged_build_preserves_structure_and_skips_marked_duplicates(tmp_path):
    poetree = tmp_path / "en.zip"
    canonical = {
        "id": "canonical",
        "title": "A poem",
        "author": [{"name": "First Author"}, {"name": "Second Author"}],
        "source": {"title": "Collection", "corpus": "gutenberg"},
        "duplicate": False,
        "body": [
            {"stanza_id": 0, "text": "First line"},
            {"stanza_id": 1, "text": "Second line"},
        ],
    }
    duplicate = {
        **canonical,
        "id": "duplicate",
        "duplicate": "canonical",
    }
    with zipfile.ZipFile(poetree, "w") as archive:
        archive.writestr("en/canonical.json", json.dumps(canonical))
        archive.writestr("en/duplicate.json", json.dumps(duplicate))

    gutenberg = tmp_path / "gutenberg.ndjson.gz"
    with gzip.open(gutenberg, "wt", encoding="utf-8") as handle:
        for gid, lines in ((1, ("one", "two", "three")), (2, ("four", "five"))):
            for line in lines:
                handle.write(json.dumps({"gid": gid, "s": line}) + "\n")

    output = tmp_path / "merged.jsonl"
    manifest_path = tmp_path / "merged.manifest.json"
    manifest = build_merged(
        argparse.Namespace(
            poetree=poetree,
            gutenberg=gutenberg,
            output=output,
            manifest=manifest_path,
            excerpt_lines=2,
            download=False,
            keep_poetree_duplicates=False,
        )
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 4
    assert rows[0]["text"] == "First line\n\nSecond line"
    assert rows[0]["source"]["author"] == ["First Author", "Second Author"]
    assert [row["id"] for row in rows[1:]] == [
        "gutenberg:1:00000",
        "gutenberg:1:00001",
        "gutenberg:2:00000",
    ]
    assert rows[1]["text"] == "one\ntwo"
    assert rows[2]["text"] == "three"
    assert rows[3]["text"] == "four\nfive"
    assert manifest["records_written"] == 4
    assert manifest["sources"]["poetree"]["records_seen"] == 2
    assert manifest["sources"]["poetree"]["records_written"] == 1
    assert manifest["sources"]["gutenberg"]["gutenberg_books"] == 2
    assert manifest["sources"]["gutenberg"]["gutenberg_lines"] == 5
    assert manifest_path.exists()


def test_combine_files_is_atomic_and_removes_sources(tmp_path):
    first = tmp_path / "first.part"
    second = tmp_path / "second.part"
    output = tmp_path / "training.jsonl"
    first.write_bytes(b"first\n")
    second.write_bytes(b"second\n")
    combine_files([first, second], output)
    assert output.read_bytes() == b"first\nsecond\n"
    assert not first.exists()
    assert not second.exists()
    assert not (tmp_path / "training.jsonl.part").exists()


def test_streaming_real_poems_matches_in_memory_builder(tmp_path, monkeypatch):
    import form_model.analyzer as analyzer_module
    import form_model.dataset as dataset_module

    class FakeAnalyzer:
        def analyze(self, text):
            return pantoum_record()

    monkeypatch.setattr(analyzer_module, "FormAnalyzer", FakeAnalyzer)
    monkeypatch.setattr(dataset_module, "FormAnalyzer", FakeAnalyzer)

    poems = tmp_path / "poems.jsonl"
    rows = [
        {"id": "one", "text": "A\nB\nC\nD"},
        {"id": "two", "text": "E\nF\nG\nH", "source": {"origin": "test"}},
    ]
    poems.write_text("".join(json.dumps(row) + "\n" for row in rows))
    expected_root = tmp_path / "expected"
    dataset_module.build_dataset(
        expected_root,
        fixtures={"forms": []},
        poems_path=poems,
    )

    parts = tmp_path / "parts"
    parts.mkdir()
    process_real_poems(
        0,
        1,
        input_path=poems,
        parts=parts,
        run_id="test",
        max_records=None,
        holdout_forms=("refrain_octave",),
        holdout_operators=(("repetition", "rhyme"),),
    )
    actual = (parts / "worker-00.training.jsonl").read_text()
    expected = (expected_root / "training.jsonl").read_text()
    assert actual == expected
    assert (parts / "worker-00.skipped.jsonl").read_text() == (
        expected_root / "skipped.jsonl"
    ).read_text()

    stats = stats_from_json(json.loads((parts / "worker-00.stats.json").read_text()))
    assert stats["input_poems"] == 2
    assert stats["examples"] == len(actual.splitlines())
    assert len(stats["poem_ids"]) == 2
