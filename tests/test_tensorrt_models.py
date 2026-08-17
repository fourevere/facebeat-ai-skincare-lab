"""CPU-only checks for TensorRT preprocessing and result aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import cosmetic.runtime.trt_models as models
from cosmetic.runtime.trt_models import (
    AcneTensorRTModel,
    DryOilyTensorRTModel,
    FaceBeatTensorRTModel,
)


class _FakeRunner:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs = outputs
        self.input: np.ndarray | None = None

    def infer(self, value: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
        self.input = value
        return self.outputs, 2.5

    def close(self) -> None:
        pass


def test_acne_model_preserves_three_output_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "_rgb_chw", lambda _image: np.zeros((3, 224, 224), dtype=np.float32))
    model = object.__new__(AcneTensorRTModel)
    model.runner = _FakeRunner(
        {
            "severity4": np.array([[0.1, 0.2, 0.6, 0.1]] * 5, dtype=np.float32),
            "count_grade4": np.array([[0.1, 0.2, 0.6, 0.1]] * 5, dtype=np.float32),
            "count65": np.eye(65, dtype=np.float32)[[4, 4, 4, 4, 4]],
        }
    )

    result = model.predict_faces([np.zeros((300, 200, 3), dtype=np.uint8)] * 5)

    assert model.runner.input.shape == (5, 3, 224, 224)
    assert result["grade"] == 2
    assert result["acne_count"] == 5
    assert result["frames"] == 5


def test_dry_oily_model_uses_probability_mean_not_mean_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "_dry_oily_chw", lambda _image: np.zeros((3, 224, 224), dtype=np.float32))
    model = object.__new__(DryOilyTensorRTModel)
    model.runner = _FakeRunner(
        {"logits": np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0]], dtype=np.float32)}
    )

    result = model.infer_crops([np.zeros((224, 224, 3), dtype=np.uint8)] * 3)

    assert model.runner.input.shape == (3, 3, 224, 224)
    assert result["label"] == "oily"
    assert result["oily_probability"] > result["dry_probability"]


def test_facebeat_preprocess_and_class_order_are_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        FaceBeatTensorRTModel,
        "_preprocess",
        staticmethod(lambda _image: np.zeros((1, 3, 224, 224), dtype=np.float32)),
    )
    model = object.__new__(FaceBeatTensorRTModel)
    model.runner = _FakeRunner(
        {"output0": np.array([[0.05, 0.7, 0.05, 0.05, 0.1, 0.05]], dtype=np.float32)}
    )

    result = model.predict(np.zeros((240, 400, 3), dtype=np.uint8))

    assert model.runner.input.shape == (1, 3, 224, 224)
    assert result == {"label": "brow_raise", "probability": np.float32(0.7)}


def test_facebeat_warmup_uses_the_static_input_shape() -> None:
    model = object.__new__(FaceBeatTensorRTModel)
    model.runner = _FakeRunner(
        {"output0": np.zeros((1, 6), dtype=np.float32)}
    )

    model.warmup()

    assert model.runner.input.shape == (1, 3, 224, 224)


def test_device_parity_checks_dry_oily_logits_probabilities_and_mean_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logits = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    probabilities = models._softmax_rows(logits)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "parity": {
                    "checks": [
                        {
                            "fixture": "black",
                            "expected_logits": logits.tolist(),
                            "expected_probabilities": probabilities.tolist(),
                            "mean_probabilities": probabilities.mean(axis=0).tolist(),
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    runner = _FakeRunner({"logits": logits})
    monkeypatch.setattr(models, "TensorRTRunner", lambda *_args, **_kwargs: runner)

    result = models.verify_engine_parity(
        "dry_oily", tmp_path / "model.engine", metadata, atol=0.005, rtol=0.01
    )

    assert result["status"] == "pass"
    assert result["fixtures"] == 1
    assert result["labels_exact"] is True
