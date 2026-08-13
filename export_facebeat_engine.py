"""학습 PT를 현재 Jetson용 TensorRT FP16 engine으로 변환하고 로드 검증합니다."""

from __future__ import annotations

import argparse
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=BASE_DIR / "models" / "facebeat_yolo26s_best.pt")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace GiB")
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA PyTorch가 준비되지 않았습니다. 먼저 `python3 check_jetson_gpu.py`가 "
            "[OK]를 출력하도록 JetPack용 PyTorch를 설치하세요."
        )
    try:
        import tensorrt as trt
    except ImportError as exception:
        raise SystemExit("TensorRT Python 모듈을 찾지 못했습니다. JetPack 설치를 확인하세요.") from exception

    from ultralytics import YOLO

    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"PT 모델을 찾지 못했습니다: {model_path}")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__} / CUDA: {torch.version.cuda}")
    print(f"TensorRT: {trt.__version__}")
    print("FP16 TensorRT engine 변환을 시작합니다...")
    exported = YOLO(str(model_path), task="classify").export(
        format="engine",
        imgsz=args.imgsz,
        half=True,
        device=0,
        batch=1,
        workspace=args.workspace,
    )
    engine_path = Path(str(exported)).resolve()
    if not engine_path.exists():
        raise SystemExit(f"변환 결과를 찾지 못했습니다: {engine_path}")

    # 직렬화된 engine이 현재 장치에서 실제로 열리는지 검증합니다.
    YOLO(str(engine_path), task="classify")
    print(f"\n[OK] engine 생성·로드 검증 완료: {engine_path}")
    print(".env를 다음처럼 변경하세요:")
    print(f"FACE_MODEL_PATH=models/{engine_path.name}")
    print("FACE_MODEL_DEVICE=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
