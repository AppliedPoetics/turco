import json

import pytest

from form_model.m4 import M4Config, _load_and_validate, _rights_review
from form_model.m4_data import write_question_jsonl
from form_model.questions import Question, QuestionOption, QuestionTriple


def real_triple(poem_id="en/1"):
    return QuestionTriple(
        "A real archived line",
        Question(
            "line_1_syllables",
            "noul",
            "Does line 1 contain exactly 5 syllables?",
            (
                QuestionOption("true", "True", "Supported by the analyzer"),
                QuestionOption("false", "False", "Not supported by the analyzer"),
            ),
            {"rule": "syllable_count"},
        ),
        {"true": 1.0},
        {
            "corpus": "poetree.en",
            "poem_id": poem_id,
            "structural_form": "lines=1;stanza_lengths=1",
            "operators": ["syllable_count"],
            "provenance": {
                "dataset": "PoeTree",
                "dataset_version": "1.0.0",
                "archive_md5": "66d12f53340624a203e81187ad865fdf",
                "license": "CC BY-SA 4.0",
                "rights_review": {
                    "status": "cleared",
                    "jurisdictions": ["US"],
                    "reviewer": "rights-reviewer",
                    "reviewed_at": "2026-12-26",
                    "gutenberg_ebook_id": 123,
                    "gutenberg_url": "https://www.gutenberg.org/ebooks/123",
                    "rights_statement": "Public domain in the USA",
                },
            },
        },
    )


def test_m4_requires_complete_rights_provenance():
    assert _rights_review(real_triple())["jurisdictions"] == ["US"]
    value = real_triple().to_dict()
    del value["source"]["provenance"]["rights_review"]["gutenberg_ebook_id"]
    with pytest.raises(ValueError, match="gutenberg_ebook_id"):
        _rights_review(QuestionTriple.from_dict(value))
    value = real_triple().to_dict()
    value["source"]["provenance"]["license"] = "CC BY-NC-SA 4.0"
    with pytest.raises(ValueError, match="license"):
        _rights_review(QuestionTriple.from_dict(value))


def test_m4_config_builds_checkpoint_initialization(tmp_path):
    path = tmp_path / "m4.json"
    path.write_text(
        json.dumps(
            {
                "questions_path": "questions.jsonl",
                "initial_checkpoint": "m3/best_model",
                "output_dir": "m4-runs",
                "holdout_operator_combinations": [["stress", "rhyme"]],
                "training": {"device": "cpu", "max_steps": 1},
            }
        )
    )
    config = M4Config.from_json(path)
    training = config.training_config()
    assert training.initial_checkpoint == "m3/best_model"
    assert training.output_dir == "m4-runs"
    assert training.max_steps == 1
    assert config.holdout_operator_combinations == (("stress", "rhyme"),)


def test_m4_input_limit_keeps_whole_poems(tmp_path):
    path = tmp_path / "questions.jsonl"
    write_question_jsonl(path, [real_triple("en/2"), real_triple("en/1")])
    config = M4Config(
        questions_path=str(path),
        initial_checkpoint="unused",
        max_poems=1,
    )
    triples = _load_and_validate(config)
    assert len(triples) == 1
    assert triples[0].source["poem_id"] == "en/1"


def test_m4_cli_returns_summary(monkeypatch, capsys):
    from form_model.cli import main

    expected = {"status": "partial"}
    monkeypatch.setattr("form_model.m4.run_m4_config", lambda _: expected)
    assert main(["m4-train", "configs/m4-real.json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
