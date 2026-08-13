"""피부 분석 모델 연결 지점.

현재 기본값은 UI와 Ollama 데이터 전달을 즉시 시험할 수 있는 데모 결과입니다.
실제 모델을 연결할 때는 analyze_skin(frame_bgr)의 반환 형식만 유지하면 됩니다.
"""

from __future__ import annotations

from typing import Any


def analyze_skin(frame_bgr: Any | None) -> dict:
    """OpenCV BGR 프레임을 받아 화면에서 사용하는 피부 지표를 반환합니다."""
    # TODO: 이 부분에서 TensorRT/ONNX/PyTorch 모델 추론 결과를 아래 형식으로 변환하세요.
    return {
        "skin_type_prefix": "수분이 부족한",
        "skin_type": "복합성 피부",
        "confidence": 94,
        "summary": "T존은 유분이 다소 높고 볼 부위는 수분이 부족해요. 자극을 줄인 수분 공급과 유수분 균형 관리가 필요합니다.",
        "coach_tip": "오늘은 각질 제거보다 진정과 보습에 집중하세요.",
        "chat_context": "수분 부족 복합성 · 홍조 주의",
        "metrics": [
            {"name": "수분", "value": 42, "status": "부족", "level": "care"},
            {"name": "유분", "value": 68, "status": "다소 높음", "level": "warning"},
            {"name": "민감도", "value": 31, "status": "양호", "level": "good"},
            {"name": "홍조", "value": 57, "status": "주의", "level": "warning"},
            {"name": "탄력", "value": 73, "status": "양호", "level": "good"},
            {"name": "모공", "value": 46, "status": "보통", "level": "care"},
        ],
    }
