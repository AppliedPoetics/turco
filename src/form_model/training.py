"""Configuration-driven training from frozen datasets."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from form_model.dataset import lazy_training_partitions, load_dataset
from form_model.trainer import FormModelTrainer, TrainingConfig

LAZY_DATASET_THRESHOLD_BYTES = 1024**3


def run_training(
    path: str | Path,
    *,
    data: str | Path,
    smoke: bool = False,
    device: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train from an existing dataset without any data-generation side effects."""
    config = TrainingConfig.from_json(path)
    if smoke:
        config = replace(config, epochs=1, max_steps=2, eval_every=2, log_every=1)
    if device is not None:
        config = replace(config, device=device)
    if output_dir is not None:
        config = replace(config, output_dir=str(output_dir))
    root = Path(data)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    training_path = root / manifest["files"]["training"]
    if training_path.stat().st_size >= LAZY_DATASET_THRESHOLD_BYTES:
        print(f"Indexing {training_path} for memory-bounded training", flush=True)
        train, calibration, form_meta, operator_meta, _ = lazy_training_partitions(
            root,
            holdout_forms=config.holdout_forms,
            holdout_operator_combinations=config.holdout_operator_combinations,
        )
        print(
            f"Indexed {len(train)} training and {len(calibration)} calibration examples",
            flush=True,
        )
        return FormModelTrainer(config).train(
            train,
            calibration_triples=calibration,
            split_metadata=form_meta,
            operator_metadata=operator_meta,
        )
    triples, _ = load_dataset(data)
    return FormModelTrainer(config).train(triples)
