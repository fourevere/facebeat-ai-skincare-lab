"""Start the real PC webcam path with every TensorRT engine disabled."""

from __future__ import annotations

import sys


def _preflight() -> None:
    if sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)}:
        raise SystemExit(
            "PC 웹캠 모드는 64비트 Python 3.10~3.12가 필요합니다. "
            "PC_웹캠_실행방법.md를 확인해 주세요."
        )
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"PC 웹캠 모듈을 불러오지 못했습니다: {exc.name}. "
            "python -m pip install -r requirements-pc.txt를 실행해 주세요."
        ) from exc


if __name__ == "__main__":
    _preflight()
    if "--pc-webcam" not in sys.argv[1:]:
        sys.argv.insert(1, "--pc-webcam")
    from cosmetic.runtime.server import main

    main()
