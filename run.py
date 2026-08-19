"""Start the FACE BEAT Jetson web service."""

from __future__ import annotations

import platform
import sys


def _preflight() -> None:
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(
            "Python 3.10이 필요합니다. README의 /usr/bin/python3 명령으로 "
            "가상환경을 다시 만들어 주세요."
        )
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        raise SystemExit("이 실행본은 Jetson aarch64 전용입니다.")
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import tensorrt  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"필수 Jetson 모듈을 불러오지 못했습니다: {exc.name}. "
            "가상환경을 --system-site-packages 옵션으로 만들었는지 확인하세요."
        ) from exc


if __name__ == "__main__":
    _preflight()
    from cosmetic.runtime.server import main

    main()
