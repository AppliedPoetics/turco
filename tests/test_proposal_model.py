import json

import pytest
from test_proposal_questions import manual_record, tiny_spec

from form_model.proposal_model import ProposalModelConfig, RealPoemModelScorer


def test_proposal_model_config_loads_proposer_and_runtime(tmp_path):
    path = tmp_path / "proposal.json"
    path.write_text(
        json.dumps(
            {
                "checkpoint": "real/best_model",
                "accepted_poems": "accepted.jsonl",
                "split_metadata": "splits.json",
                "evaluation_poems": 2,
                "max_questions_per_candidate": 32,
                "proposer": {"generations": 1, "population_size": 2},
            }
        )
    )
    config = ProposalModelConfig.from_json(path)
    assert config.checkpoint == "real/best_model"
    assert config.evaluation_poems == 2
    assert config.max_questions_per_candidate == 32
    assert config.proposer_config().generations == 1
    assert config.proposer_config().population_size == 2


class PerfectPredictor:
    def predict(self, triples):
        return [{"probabilities": dict(triple.target)} for triple in triples]


def test_real_training_scorer_combines_detectability_and_evidence_coverage():
    scorer = RealPoemModelScorer(
        PerfectPredictor(),
        [{"poem_id": "poem-a", "record": manual_record()}],
        max_questions=2,
    )
    components = scorer.score(tiny_spec(), None)
    assert components["detectability"] == 1.0
    assert components["brier"] == 0.0
    assert components["evidence_coverage"] == 1.0
    assert components["total"] == 1.0
    assert components["question_count"] == 2
    assert components["total_constraint_count"] == 8
    assert scorer.history[0]["candidate_hash"]


def test_real_training_scorer_preserves_unknown_coverage():
    scorer = RealPoemModelScorer(
        PerfectPredictor(),
        [
            {
                "poem_id": "poem-a",
                "record": manual_record(structure=False, meter=False),
            }
        ],
    )
    components = scorer.score(tiny_spec(), None)
    assert components["question_count"] == 1
    assert components["evidence_coverage"] == pytest.approx(1 / 8)
    assert components["total"] == pytest.approx(1 / 8)


def test_proposal_model_cli_returns_summary(monkeypatch, capsys):
    from form_model.cli import main

    expected = {"proposal": {"status": "shortlist_ready"}}
    monkeypatch.setattr(
        "form_model.proposal_model.run_proposal_model_config", lambda _: expected
    )
    assert main(["score-proposals", "configs/propose-full.json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
