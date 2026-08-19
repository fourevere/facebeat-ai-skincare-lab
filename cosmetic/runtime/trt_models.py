"""Preprocess and summarize the three TensorRT model contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cosmetic.runtime.tensorrt_runner import TensorRTRunner

ACNE_MEAN = np.array([0.45815152, 0.36124200, 0.29348266], dtype=np.float32)
ACNE_STD = np.array([0.28147690, 0.22630600, 0.20132513], dtype=np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
ACNE_GRADE_NAMES = ("Grade 0", "Grade 1", "Grade 2", "Grade 3")
ACNE_GRADE_DESC = ("Mild", "Moderate", "Severe", "Very Severe")
FACEBEAT_LABELS = (
    "big_o",
    "brow_raise",
    "cheek_lift",
    "lip_pucker",
    "neutral",
    "other",
)


def _rgb_chw(image_bgr: Any, size: int = 224) -> np.ndarray:
    import cv2

    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))


def _dry_oily_chw(image_bgr: Any) -> np.ndarray:
    import cv2
    from PIL import Image

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resampling = getattr(Image, "Resampling", Image)
    resized = Image.fromarray(rgb).resize((224, 224), resample=resampling.BILINEAR)
    tensor = np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))
    return np.ascontiguousarray((tensor - IMAGENET_MEAN) / IMAGENET_STD)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    stable = logits.astype(np.float32) - np.max(logits, axis=1, keepdims=True)
    exponent = np.exp(stable)
    return exponent / np.sum(exponent, axis=1, keepdims=True)


class AcneTensorRTModel:
    def __init__(self, engine_path: Path) -> None:
        self.runner = TensorRTRunner(
            engine_path,
            input_name="images",
            output_names=("severity4", "count_grade4", "count65"),
        )

    def warmup(self) -> None:
        self.runner.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))

    def predict_faces(self, faces_bgr: list[Any]) -> dict[str, object]:
        if not faces_bgr:
            raise ValueError("Acne input faces are empty")
        tensors = [
            (_rgb_chw(face) - ACNE_MEAN[:, None, None]) / ACNE_STD[:, None, None]
            for face in faces_bgr
        ]
        outputs, elapsed_ms = self.runner.infer(np.stack(tensors))
        severity = np.mean(outputs["severity4"].astype(np.float32), axis=0)
        count_grade = np.mean(outputs["count_grade4"].astype(np.float32), axis=0)
        count65 = np.mean(outputs["count65"].astype(np.float32), axis=0)
        scores = 0.5 * (severity + count_grade)
        denominator = float(np.sum(scores))
        probabilities = (
            np.full(4, 0.25, dtype=np.float32)
            if abs(denominator) < 1e-12
            else scores / denominator
        )
        grade = int(np.argmax(scores))
        return {
            "grade": grade,
            "grade_name": ACNE_GRADE_NAMES[grade],
            "grade_desc": ACNE_GRADE_DESC[grade],
            "probs": [float(value) for value in probabilities],
            "acne_count": int(np.argmax(count65)) + 1,
            "infer_ms": elapsed_ms,
            "frames": len(faces_bgr),
        }

    def close(self) -> None:
        self.runner.close()


class DryOilyTensorRTModel:
    classes = ("dry", "oily")

    def __init__(self, engine_path: Path) -> None:
        self.runner = TensorRTRunner(
            engine_path,
            input_name="images",
            output_names=("logits",),
        )

    def warmup(self) -> None:
        self.runner.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))

    def infer_crops(self, crops_bgr: list[Any]) -> dict[str, object]:
        if not 1 <= len(crops_bgr) <= 5:
            raise ValueError("Dry/Oily requires a batch between one and five")
        tensors = [_dry_oily_chw(crop) for crop in crops_bgr]
        outputs, elapsed_ms = self.runner.infer(np.stack(tensors))
        probabilities = _softmax_rows(outputs["logits"])
        mean_probability = probabilities.mean(axis=0)
        prediction = int(np.argmax(mean_probability))
        return {
            "label": self.classes[prediction],
            "confidence": float(mean_probability[prediction]),
            "dry_probability": float(mean_probability[0]),
            "oily_probability": float(mean_probability[1]),
            "infer_ms": elapsed_ms,
            "frames": len(crops_bgr),
            "input_preprocessing": (
                "mediapipe_eye_alignment_natural_fullface_square_crop"
            ),
        }

    def close(self) -> None:
        self.runner.close()


class FaceBeatTensorRTModel:
    def __init__(self, engine_path: Path) -> None:
        self.runner = TensorRTRunner(
            engine_path,
            input_name="images",
            output_names=("output0",),
        )

    def warmup(self) -> None:
        self.runner.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))

    @staticmethod
    def _preprocess(frame_bgr: Any) -> np.ndarray:
        import cv2

        height, width = frame_bgr.shape[:2]
        if height < width:
            resized_height, resized_width = 224, round(width * 224 / height)
        else:
            resized_width, resized_height = 224, round(height * 224 / width)
        resized = cv2.resize(
            frame_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        top = (resized_height - 224) // 2
        left = (resized_width - 224) // 2
        crop = resized[top : top + 224, left : left + 224]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        return tensor[None, ...]

    def predict(self, frame_bgr: Any) -> dict[str, object]:
        outputs, _elapsed_ms = self.runner.infer(self._preprocess(frame_bgr))
        probabilities = outputs["output0"].astype(np.float32).reshape(-1)
        if probabilities.shape != (6,):
            raise RuntimeError("FaceBeat output shape differs from six classes")
        index = int(np.argmax(probabilities))
        return {
            "label": FACEBEAT_LABELS[index],
            "probability": float(probabilities[index]),
        }

    def close(self) -> None:
        self.runner.close()
