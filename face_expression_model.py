"""FACE BEAT 표정 분류 모델 어댑터.

Ultralytics 분류용 PT/TensorRT engine을 지연 로드하고, OpenCV 프레임에서
가장 큰 얼굴을 찾아 학습 모델에 전달합니다. 모델을 불러오지 못해도 앱의
피부 분석·다마고치 기능은 계속 사용할 수 있도록 상태를 API로 노출합니다.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:  # pragma: no cover - UI 전용 PC 실행 허용
    cv2 = None


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "facebeat_yolo26s_best.pt"
GAME_LABELS = ("brow_raise", "cheek_lift", "lip_pucker", "big_o")


class FaceExpressionModel:
    def __init__(self) -> None:
        configured = os.getenv("FACE_MODEL_PATH", str(DEFAULT_MODEL_PATH))
        path = Path(configured).expanduser()
        self.model_path = path if path.is_absolute() else (BASE_DIR / path).resolve()
        self.configured_device = os.getenv("FACE_MODEL_DEVICE", "auto").strip().lower()
        self.image_size = int(os.getenv("FACE_MODEL_IMGSZ", "224"))
        self.confidence_threshold = float(os.getenv("FACE_MODEL_CONFIDENCE", "0.62"))
        self._model: Any | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self._cascade: Any | None = None
        self.device = self._resolve_device(self.configured_device)

    def _resolve_device(self, requested: str) -> str:
        """CUDA를 쓸 수 없으면 PT/ONNX 모델은 CPU로 안전하게 폴백합니다."""
        candidate = "0" if requested in {"", "auto"} else requested
        if candidate == "cpu":
            return "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                return candidate
            self._load_error = "CUDA를 사용할 수 없어 CPU로 자동 전환했습니다."
        except Exception as exception:
            self._load_error = f"PyTorch CUDA 확인 실패, CPU 사용: {exception}"

        if self.model_path.suffix.lower() == ".engine":
            raise RuntimeError(
                "TensorRT .engine 모델은 CUDA가 필요하지만 현재 PyTorch에서 CUDA를 "
                "사용할 수 없습니다. Jetson용 CUDA PyTorch를 설치하거나 PT 모델과 "
                "FACE_MODEL_DEVICE=cpu를 사용하세요."
            )
        return "cpu"

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.model_path.exists():
                raise FileNotFoundError(f"표정 모델이 없습니다: {self.model_path}")
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(self.model_path), task="classify")
                self._load_error = None
                return self._model
            except Exception as exception:
                self._load_error = str(exception)
                raise RuntimeError(f"FACE BEAT 모델 로드 실패: {exception}") from exception

    def _face_crop(self, frame_bgr: Any) -> tuple[Any, list[int] | None]:
        """Haar 얼굴 검출 후 여백을 둔 정사각형 crop. 실패 시 중앙 crop."""
        height, width = frame_bgr.shape[:2]
        box: list[int] | None = None
        if cv2 is not None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            if self._cascade is None:
                cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                self._cascade = cv2.CascadeClassifier(str(cascade_path))
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._cascade.detectMultiScale(
                gray, scaleFactor=1.12, minNeighbors=5, minSize=(80, 80)
            )
            if len(faces):
                x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
                side = int(max(w, h) * 1.35)
                cx, cy = x + w // 2, y + h // 2
                x1 = max(0, cx - side // 2)
                y1 = max(0, cy - side // 2)
                x2 = min(width, x1 + side)
                y2 = min(height, y1 + side)
                x1 = max(0, x2 - side)
                y1 = max(0, y2 - side)
                box = [int(x1), int(y1), int(x2), int(y2)]

        if box is None:
            side = min(height, width)
            x1, y1 = (width - side) // 2, (height - side) // 2
            box = [x1, y1, x1 + side, y1 + side]
        x1, y1, x2, y2 = box
        return frame_bgr[y1:y2, x1:x2], box

    def predict(self, frame_bgr: Any) -> dict[str, Any]:
        if frame_bgr is None:
            raise ValueError("추론할 카메라 프레임이 없습니다.")
        model = self._load()
        crop, face_box = self._face_crop(frame_bgr)
        started = time.perf_counter()
        result = model.predict(
            source=crop,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )[0]
        if result.probs is None:
            raise RuntimeError("분류 모델 출력(probs)이 없습니다.")

        probabilities = result.probs.data.detach().float().cpu().tolist()
        names = result.names
        label_scores = {
            str(names[index] if isinstance(names, dict) else names[index]): round(float(score), 6)
            for index, score in enumerate(probabilities)
        }
        top_label = max(label_scores, key=label_scores.get)
        confidence = label_scores[top_label]
        accepted = top_label in GAME_LABELS and confidence >= self.confidence_threshold
        return {
            "label": top_label,
            "confidence": confidence,
            "accepted": accepted,
            "game_label": top_label if accepted else None,
            "scores": label_scores,
            "face_box": face_box,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def status(self) -> dict[str, Any]:
        return {
            "configured": True,
            "exists": self.model_path.exists(),
            "loaded": self._model is not None,
            "path": str(self.model_path),
            "device": self.device,
            "configured_device": self.configured_device,
            "device_fallback": self.configured_device not in {"", "auto", self.device},
            "confidence_threshold": self.confidence_threshold,
            "classes": list(GAME_LABELS),
            "error": self._load_error,
        }


face_expression_model = FaceExpressionModel()
