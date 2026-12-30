"""Route structural and source-tag inference to their specialized checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from form_model.tag_inference import TagInferenceEngine

STRUCTURAL_ROUTE = "m6-structural"
TAG_ROUTE = "m7-form-tags-v3"


class TwoRouteInferenceEngine:
    """Keep structural and form-tag tasks independent to avoid task interference."""

    def __init__(
        self,
        structural_checkpoint: str | Path,
        tag_bundle: str | Path,
        *,
        structural_answerer: Any | None = None,
        tag_engine: Any | None = None,
        device: str = "auto",
        max_length: int = 1024,
        batch_size: int = 32,
        phonetic: bool = True,
    ):
        self.structural_checkpoint = Path(structural_checkpoint)
        self.tag_bundle = Path(tag_bundle)
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.phonetic = phonetic
        self._structural_answerer = structural_answerer
        self.tag_engine = tag_engine

    def answer_structural(
        self,
        poem_text: str,
        question: str,
        *,
        names: Iterable[str] | None = None,
        options: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if self._structural_answerer is None:
            from form_model.inference import answer_question

            answerer = answer_question
        else:
            answerer = self._structural_answerer
        result = answerer(
            poem_text,
            question,
            checkpoint=self.structural_checkpoint,
            names=names,
            options=options,
            device=self.device,
            max_length=self.max_length,
            phonetic=self.phonetic,
        )
        result.update(
            {
                "route": STRUCTURAL_ROUTE,
                "structural_checkpoint": str(self.structural_checkpoint),
            }
        )
        return result

    def classify_tags(
        self,
        poem_text: str,
        *,
        request: str | None = None,
        tags: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if self.tag_engine is None:
            self.tag_engine = TagInferenceEngine(
                self.tag_bundle,
                device=self.device,
                max_length=self.max_length,
                batch_size=self.batch_size,
                phonetic=self.phonetic,
            )
        result = self.tag_engine.classify(poem_text, request=request, tags=tags)
        result["route"] = TAG_ROUTE
        result["tag_bundle"] = str(self.tag_bundle)
        return result
