"""FACE BEAT TensorRT 직접 추론 모듈.

PyTorch / torchvision / ultralytics를 사용하지 않습니다.
TensorRT + PyCUDA + OpenCV만 사용합니다.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = (
    BASE_DIR / "models" / "facebeat_yolo26s_best.engine"
)

DEFAULT_LABEL_PATH = (
    BASE_DIR / "models" / "labels.json"
)

GAME_LABELS = (
    "brow_raise",
    "cheek_lift",
    "lip_pucker",
    "big_o",
)


class TensorRTEngine:
    def __init__(self, engine_path: Path):
        import tensorrt as trt
        import pycuda.driver as cuda

        # 중요:
        # pycuda.autoinit 사용 금지.
        # Flask의 요청 thread와 CUDA context 충돌을 막기 위해
        # primary context를 직접 관리한다.
        cuda.init()

        self.trt = trt
        self.cuda = cuda

        self.cuda_context = cuda.Device(0).retain_primary_context()
        self._infer_lock = threading.Lock()

        self.logger = trt.Logger(trt.Logger.WARNING)

        # TensorRT engine/context/stream 생성 시에만 CUDA context push
        self.cuda_context.push()

        try:
            with open(engine_path, "rb") as f:
                runtime = trt.Runtime(self.logger)
                self.engine = runtime.deserialize_cuda_engine(f.read())

            if self.engine is None:
                raise RuntimeError(
                    f"TensorRT engine 로드 실패: {engine_path}"
                )

            self.context = self.engine.create_execution_context()

            if self.context is None:
                raise RuntimeError(
                    "TensorRT execution context 생성 실패"
                )

            self.stream = cuda.Stream()

            self.input_name = None
            self.output_names = []

            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)

                if mode == trt.TensorIOMode.INPUT:
                    self.input_name = name
                else:
                    self.output_names.append(name)

            if self.input_name is None:
                raise RuntimeError(
                    "TensorRT 입력 tensor를 찾지 못했습니다."
                )

            if not self.output_names:
                raise RuntimeError(
                    "TensorRT 출력 tensor를 찾지 못했습니다."
                )

        finally:
            # 반드시 현재 thread의 CUDA context 제거
            cuda.Context.pop()

        print("[TensorRT] engine loaded")
        print("[TensorRT] input :", self.input_name)
        print("[TensorRT] output:", self.output_names)

    def infer(self, input_array: np.ndarray) -> list[np.ndarray]:
        input_array = np.ascontiguousarray(input_array)

        # TensorRT execution context는 동시에 여러 Flask thread가
        # 사용하지 않도록 lock
        with self._infer_lock:

            self.cuda_context.push()

            d_input = None
            device_outputs = []

            try:
                input_shape = tuple(input_array.shape)

                engine_shape = tuple(
                    self.engine.get_tensor_shape(
                        self.input_name
                    )
                )

                # Dynamic shape 대응
                if any(x < 0 for x in engine_shape):
                    ok = self.context.set_input_shape(
                        self.input_name,
                        input_shape,
                    )

                    if not ok:
                        raise RuntimeError(
                            f"TensorRT input shape 설정 실패: "
                            f"{self.input_name}={input_shape}"
                        )

                input_dtype = self.trt.nptype(
                    self.engine.get_tensor_dtype(
                        self.input_name
                    )
                )

                input_array = input_array.astype(
                    input_dtype,
                    copy=False,
                )

                # Input GPU memory
                d_input = self.cuda.mem_alloc(
                    input_array.nbytes
                )

                self.context.set_tensor_address(
                    self.input_name,
                    int(d_input),
                )

                self.cuda.memcpy_htod_async(
                    d_input,
                    input_array,
                    self.stream,
                )

                outputs = []

                # Output GPU memory
                for name in self.output_names:

                    shape = tuple(
                        self.context.get_tensor_shape(
                            name
                        )
                    )

                    if any(x < 0 for x in shape):
                        raise RuntimeError(
                            f"TensorRT output shape 미확정: "
                            f"{name}={shape}"
                        )

                    dtype = self.trt.nptype(
                        self.engine.get_tensor_dtype(
                            name
                        )
                    )

                    host_output = np.empty(
                        shape,
                        dtype=dtype,
                    )

                    device_output = (
                        self.cuda.mem_alloc(
                            host_output.nbytes
                        )
                    )

                    self.context.set_tensor_address(
                        name,
                        int(device_output),
                    )

                    outputs.append(host_output)
                    device_outputs.append(
                        device_output
                    )

                success = (
                    self.context.execute_async_v3(
                        stream_handle=
                        self.stream.handle
                    )
                )

                if not success:
                    raise RuntimeError(
                        "TensorRT inference 실행 실패"
                    )

                for host, device in zip(
                    outputs,
                    device_outputs,
                ):
                    self.cuda.memcpy_dtoh_async(
                        host,
                        device,
                        self.stream,
                    )

                self.stream.synchronize()

                return outputs

            finally:
                # GPU allocation을 context가 살아있는 동안 먼저 해제
                for device in device_outputs:
                    try:
                        device.free()
                    except Exception:
                        pass

                if d_input is not None:
                    try:
                        d_input.free()
                    except Exception:
                        pass

                # ★ 핵심
                # Flask request thread가 끝나기 전에
                # context stack에서 반드시 pop
                self.cuda.Context.pop()


class FaceExpressionModel:
    def __init__(self) -> None:
        configured = os.getenv(
            "FACE_MODEL_PATH",
            str(DEFAULT_MODEL_PATH),
        )

        path = Path(configured).expanduser()

        self.model_path = (
            path
            if path.is_absolute()
            else (BASE_DIR / path).resolve()
        )

        self.image_size = int(
            os.getenv(
                "FACE_MODEL_IMGSZ",
                "224",
            )
        )

        self.confidence_threshold = float(
            os.getenv(
                "FACE_MODEL_CONFIDENCE",
                "0.62",
            )
        )

        self._model = None
        self._load_error = None
        self._lock = threading.Lock()
        self._cascade = None
        self._face_mesh = None
        self._face_mesh_error = None
        self._landmark_lock = threading.Lock()

        self.device = "TensorRT / CUDA"

        self.labels = self._load_labels()

    def _load_labels(self):
        try:
            with open(
                DEFAULT_LABEL_PATH,
                "r",
                encoding="utf-8",
            ) as f:
                labels = json.load(f)

            print("[FACE BEAT] labels:", labels)
            return labels

        except Exception:
            return [
                "neutral",
                "lip_pucker",
                "big_o",
                "brow_raise",
                "cheek_lift",
                "other",
            ]

    def _load(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"TensorRT engine이 없습니다: {self.model_path}"
                )

            if self.model_path.suffix.lower() != ".engine":
                raise RuntimeError(
                    "FACE_MODEL_PATH는 .engine 파일이어야 합니다."
                )

            try:
                self._model = TensorRTEngine(
                    self.model_path
                )

                self._load_error = None

                return self._model

            except Exception as e:
                self._load_error = str(e)
                raise

    def _get_face_mesh(self):
        """MediaPipe Face Mesh를 한 번 생성해 모든 요청에서 재사용합니다."""
        if self._face_mesh is False:
            return None
        if self._face_mesh is None:
            try:
                import mediapipe as mp

                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                self._face_mesh_error = None
                print("[FACE BEAT] MediaPipe Face Mesh ready")
            except Exception as exception:
                self._face_mesh = False
                self._face_mesh_error = str(exception)
                print(
                    "[FACE BEAT] MediaPipe Face Mesh unavailable: "
                    f"{exception}"
                )
                return None
        return self._face_mesh

    def _mediapipe_geometry(self, frame_bgr: Any) -> dict[str, Any]:
        """Face Mesh 랜드마크로 얼굴 정렬과 입 벌림 정도를 계산합니다."""
        height, width = frame_bgr.shape[:2]
        unavailable = {
            "ready": False,
            "face_detected": False,
            "landmark_available": False,
            "centered": False,
            "distance_ok": False,
            "angle_ok": False,
            "yaw_ok": False,
            "pitch_ok": False,
            "light_ok": False,
            "sharp_ok": False,
            "roll_deg": None,
            "yaw_ratio": None,
            "pitch_ratio": None,
            "face_width_ratio": 0.0,
            "mouth_open_ratio": 0.0,
            "brightness": 0.0,
            "sharpness": 0.0,
            "face_box": None,
        }

        mesh = self._get_face_mesh()
        if mesh is None:
            return unavailable

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        with self._landmark_lock:
            result = mesh.process(rgb)
        if not result.multi_face_landmarks:
            return unavailable

        landmarks = result.multi_face_landmarks[0].landmark

        def point(index: int) -> np.ndarray:
            landmark = landmarks[index]
            return np.asarray([landmark.x, landmark.y], dtype=np.float32)

        left_eye = (point(33) + point(133)) / 2.0
        right_eye = (point(362) + point(263)) / 2.0
        eye_mid = (left_eye + right_eye) / 2.0
        nose = point(1)
        chin = point(152)
        forehead = point(10)
        mouth_left = point(61)
        mouth_right = point(291)
        upper_lip = point(13)
        lower_lip = point(14)

        xs = np.asarray([landmark.x for landmark in landmarks], dtype=np.float32)
        ys = np.asarray([landmark.y for landmark in landmarks], dtype=np.float32)
        x_min = float(np.clip(np.min(xs), 0.0, 1.0))
        x_max = float(np.clip(np.max(xs), 0.0, 1.0))
        y_min = float(np.clip(np.min(ys), 0.0, 1.0))
        y_max = float(np.clip(np.max(ys), 0.0, 1.0))

        face_width_ratio = max(0.0, x_max - x_min)
        face_height_ratio = max(0.0, y_max - y_min)
        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0
        eye_vector = right_eye - left_eye
        eye_distance = max(float(np.linalg.norm(eye_vector)), 1e-6)
        roll_deg = float(np.degrees(np.arctan2(eye_vector[1], eye_vector[0])))
        yaw_ratio = float((nose[0] - eye_mid[0]) / eye_distance)
        vertical_span = max(float(chin[1] - forehead[1]), 1e-6)
        pitch_ratio = float((nose[1] - eye_mid[1]) / vertical_span)
        mouth_width = max(float(np.linalg.norm(mouth_right - mouth_left)), 1e-6)
        mouth_open_ratio = float(np.linalg.norm(lower_lip - upper_lip) / mouth_width)

        centered = abs(center_x - 0.5) <= 0.13 and abs(center_y - 0.5) <= 0.16
        distance_ok = 0.27 <= face_width_ratio <= 0.72
        angle_ok = abs(roll_deg) <= 9.0
        yaw_ok = abs(yaw_ratio) <= 0.18
        pitch_ok = 0.10 <= pitch_ratio <= 0.38

        gray = np.mean(frame_bgr[:, :, :3], axis=2)
        brightness = float(np.mean(gray))
        edge_x = float(np.mean(np.abs(np.diff(gray, axis=1))))
        edge_y = float(np.mean(np.abs(np.diff(gray, axis=0))))
        sharpness = edge_x + edge_y
        light_ok = 35.0 <= brightness <= 225.0
        sharp_ok = sharpness >= 4.0

        padding_x = face_width_ratio * 0.18
        padding_y = face_height_ratio * 0.18
        box_x1 = int(max(0.0, x_min - padding_x) * width)
        box_y1 = int(max(0.0, y_min - padding_y) * height)
        box_x2 = int(min(1.0, x_max + padding_x) * width)
        box_y2 = int(min(1.0, y_max + padding_y) * height)
        face_box = [box_x1, box_y1, box_x2, box_y2]

        return {
            "ready": bool(
                centered
                and distance_ok
                and angle_ok
                and yaw_ok
                and pitch_ok
                and light_ok
                and sharp_ok
            ),
            "face_detected": True,
            "landmark_available": True,
            "centered": bool(centered),
            "distance_ok": bool(distance_ok),
            "angle_ok": bool(angle_ok),
            "yaw_ok": bool(yaw_ok),
            "pitch_ok": bool(pitch_ok),
            "light_ok": bool(light_ok),
            "sharp_ok": bool(sharp_ok),
            "center_x": round(center_x, 4),
            "center_y": round(center_y, 4),
            "face_width_ratio": round(face_width_ratio, 4),
            "roll_deg": round(roll_deg, 2),
            "yaw_ratio": round(yaw_ratio, 4),
            "pitch_ratio": round(pitch_ratio, 4),
            "mouth_open_ratio": round(mouth_open_ratio, 4),
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
            "face_box": face_box,
        }

    def _face_crop(
        self,
        frame_bgr: Any,
        face_box: list[int] | None = None,
    ) -> tuple[Any, list[int]]:
        """MediaPipe 얼굴 박스를 사용하고, 미검출 시 중앙 crop으로 폴백합니다."""
        height, width = frame_bgr.shape[:2]
        box = face_box
        if box is None:
            side = min(height, width)
            x1 = (width - side) // 2
            y1 = (height - side) // 2
            box = [x1, y1, x1 + side, y1 + side]

        x1, y1, x2, y2 = [int(value) for value in box]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        crop = frame_bgr[y1:y2, x1:x2]
        return crop, [x1, y1, x2, y2]
    def _preprocess(self, crop):
        """
        Ultralytics YOLO classification 추론 방식에 맞춘 전처리.

        1. 종횡비 유지 resize
        2. center crop
        3. BGR -> RGB
        4. float32 / 255
        5. HWC -> CHW
        6. NCHW
        """

        if crop is None or crop.size == 0:
            raise ValueError("전처리할 얼굴 crop이 비어 있습니다.")

        h, w = crop.shape[:2]
        target = self.image_size

        # 짧은 변이 target 크기가 되도록 비율 유지 resize
        if h < w:
            new_h = target
            new_w = int(round(w * target / h))
        else:
            new_w = target
            new_h = int(round(h * target / w))

        image = cv2.resize(
            crop,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Center Crop
        y1 = max(0, (new_h - target) // 2)
        x1 = max(0, (new_w - target) // 2)

        image = image[
            y1:y1 + target,
            x1:x1 + target,
        ]

        # rounding 오차 방어
        if (
            image.shape[0] != target
            or image.shape[1] != target
        ):
            image = cv2.resize(
                image,
                (target, target),
                interpolation=cv2.INTER_LINEAR,
            )

        # OpenCV BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        # uint8 -> float32, 0~1
        image = image.astype(np.float32) / 255.0

        # HWC -> CHW
        image = np.transpose(
            image,
            (2, 0, 1),
        )

        # CHW -> NCHW
        image = np.expand_dims(
            image,
            axis=0,
        )

        return np.ascontiguousarray(image)
    @staticmethod
    def _softmax(x):
        x = np.asarray(
            x,
            dtype=np.float32,
        )

        x = x - np.max(x)

        exp = np.exp(x)

        return exp / np.sum(exp)

    def predict(self, frame_bgr):
        if frame_bgr is None:
            raise ValueError(
                "추론할 카메라 프레임이 없습니다."
            )

        model = self._load()

        alignment = self._mediapipe_geometry(frame_bgr)
        crop, face_box = self._face_crop(
            frame_bgr,
            alignment.get("face_box"),
        )

        tensor = self._preprocess(
            crop
        )

        started = time.perf_counter()

        outputs = model.infer(tensor)

        inference_ms = (
            time.perf_counter() - started
        ) * 1000

        output = np.asarray(
            outputs[0]
        ).reshape(-1)

        # 출력이 logits인 경우 softmax
        if (
            np.min(output) < 0
            or np.max(output) > 1
            or abs(float(np.sum(output)) - 1.0) > 0.05
        ):
            probabilities = self._softmax(output)
        else:
            probabilities = output.astype(
                np.float32
            )

        if len(probabilities) != len(self.labels):
            raise RuntimeError(
                f"모델 출력 클래스 수({len(probabilities)})와 "
                f"labels.json({len(self.labels)})이 다릅니다. "
                f"output={output.shape}"
            )

        label_scores = {
            label: round(
                float(probabilities[i]),
                6,
            )
            for i, label in enumerate(
                self.labels
            )
        }

        top_index = int(
            np.argmax(probabilities)
        )

        top_label = self.labels[
            top_index
        ]

        confidence = float(
            probabilities[top_index]
        )

        accepted = (
            top_label in GAME_LABELS
            and confidence
            >= self.confidence_threshold
        )

        return {
            "label": top_label,
            "confidence": round(
                confidence,
                6,
            ),
            "accepted": accepted,
            "game_label": (
                top_label
                if accepted
                else None
            ),
            "scores": label_scores,
            "face_box": face_box,
            "alignment": alignment,
            "inference_ms": round(
                inference_ms,
                1,
            ),
        }

    def status(self):
        return {
            "configured": True,
            "exists": self.model_path.exists(),
            "loaded": self._model is not None,
            "path": str(self.model_path),
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "classes": list(self.labels),
            "mediapipe_landmarks": self._face_mesh is not False,
            "mediapipe_error": self._face_mesh_error,
            "error": self._load_error,
        }


face_expression_model = FaceExpressionModel()







