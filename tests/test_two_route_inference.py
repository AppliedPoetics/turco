from form_model.two_route_inference import (
    STRUCTURAL_ROUTE,
    TAG_ROUTE,
    TwoRouteInferenceEngine,
)


class StructuralAnswerer:
    def __init__(self):
        self.calls = []

    def __call__(self, poem_text, question, **kwargs):
        self.calls.append((poem_text, question, kwargs))
        return {"question": question, "prediction": {"text": "true"}}


class TagEngine:
    def __init__(self):
        self.calls = []

    def classify(self, poem_text, *, request=None, tags=None):
        self.calls.append((poem_text, request, tags))
        return {"accepted": ["sonnet"], "predictions": []}


def test_structural_route_uses_only_structural_checkpoint():
    structural = StructuralAnswerer()
    tags = TagEngine()
    engine = TwoRouteInferenceEngine(
        "/models/m6",
        "/models/m7",
        structural_answerer=structural,
        tag_engine=tags,
        device="cpu",
    )
    result = engine.answer_structural("poem", "Is this fourteen lines?", options=("true", "false"))
    assert result["route"] == STRUCTURAL_ROUTE
    assert result["structural_checkpoint"] == "/models/m6"
    assert structural.calls[0][2]["options"] == ("true", "false")
    assert structural.calls[0][2]["checkpoint"].as_posix() == "/models/m6"
    assert tags.calls == []


def test_tag_route_uses_canonical_tag_engine_only():
    structural = StructuralAnswerer()
    tags = TagEngine()
    engine = TwoRouteInferenceEngine(
        "/models/m6",
        "/models/m7",
        structural_answerer=structural,
        tag_engine=tags,
    )
    result = engine.classify_tags("poem", request="sonnet or villanelle?", tags=("sonnet", "villanelle"))
    assert result["route"] == TAG_ROUTE
    assert result["tag_bundle"] == "/models/m7"
    assert result["accepted"] == ["sonnet"]
    assert tags.calls == [("poem", "sonnet or villanelle?", ("sonnet", "villanelle"))]
    assert structural.calls == []
