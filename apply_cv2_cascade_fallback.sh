#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"
TARGET="face_expression_model.py"
[[ -f "$TARGET" ]] || { echo "[FAIL] 파일 없음: $TARGET"; exit 1; }

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/cv2_cascade_${STAMP}"
mkdir -p "$BACKUP_DIR"
cp -a "$TARGET" "$BACKUP_DIR/$TARGET"

python3 - <<'PY'
from pathlib import Path

path = Path("face_expression_model.py")
text = path.read_text(encoding="utf-8")
marker = "Haar face detector unavailable;"

if marker not in text:
    method_at = text.find("    def _face_crop(")
    if method_at < 0:
        raise SystemExit("[FAIL] _face_crop 함수를 찾지 못했습니다.")
    start = text.find("        if self._cascade is None:", method_at)
    end = text.find("        if box is None:", start)
    if start < 0 or end < 0 or end <= start:
        raise SystemExit("[FAIL] 기존 Cascade 블록을 찾지 못했습니다.")

    replacement = '''        # Jetson OpenCV는 objdetect 모듈 없이 빌드되어
        # CascadeClassifier가 없는 경우가 있습니다. 얼굴 검출은 선택 사항이며,
        # 사용할 수 없으면 아래 중앙 정사각형 crop으로 안전하게 폴백합니다.
        if self._cascade is None:
            try:
                cascade_factory = getattr(
                    cv2,
                    "CascadeClassifier",
                    None,
                )
                cv2_data = getattr(cv2, "data", None)
                haarcascades = getattr(
                    cv2_data,
                    "haarcascades",
                    None,
                )
                if not callable(cascade_factory) or not haarcascades:
                    raise RuntimeError(
                        "현재 OpenCV 빌드에 CascadeClassifier가 없습니다."
                    )

                cascade_path = (
                    Path(haarcascades)
                    / "haarcascade_frontalface_default.xml"
                )
                detector = cascade_factory(str(cascade_path))
                if hasattr(detector, "empty") and detector.empty():
                    raise RuntimeError(
                        f"Haar cascade를 열 수 없습니다: {cascade_path}"
                    )
                self._cascade = detector
            except Exception as exception:
                print(
                    "[FACE BEAT] Haar face detector unavailable; "
                    f"using center crop: {exception}"
                )
                self._cascade = False

        if self._cascade is not False:
            try:
                gray = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2GRAY,
                )
                faces = self._cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=5,
                    minSize=(80, 80),
                )
            except Exception as exception:
                print(
                    "[FACE BEAT] Haar face detection failed; "
                    f"using center crop: {exception}"
                )
                self._cascade = False
                faces = []

            if len(faces):
                x, y, w, h = max(
                    faces,
                    key=lambda f: int(f[2]) * int(f[3]),
                )

                side = int(max(w, h) * 1.35)
                cx = x + w // 2
                cy = y + h // 2
                x1 = max(0, cx - side // 2)
                y1 = max(0, cy - side // 2)
                x2 = min(width, x1 + side)
                y2 = min(height, y1 + side)
                x1 = max(0, x2 - side)
                y1 = max(0, y2 - side)
                box = [
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                ]

'''
    text = text[:start] + replacement + text[end:]
    path.write_text(text, encoding="utf-8")
    print("[OK] CascadeClassifier 중앙 crop 폴백 적용")
else:
    print("[OK] 폴백이 이미 적용되어 있습니다.")
PY

python3 -m py_compile "$TARGET"

python3 - <<'PY'
import cv2
required = ("VideoCapture", "imdecode", "imencode", "resize", "cvtColor")
missing = [name for name in required if not hasattr(cv2, name)]
print("[CV2] file    :", getattr(cv2, "__file__", None))
print("[CV2] version :", getattr(cv2, "__version__", None))
print("[CV2] CascadeClassifier:", hasattr(cv2, "CascadeClassifier"))
print("[CV2] core functions    :", "OK" if not missing else f"MISSING {missing}")
if missing:
    raise SystemExit(
        "[FAIL] cv2 핵심 기능까지 없습니다. cv2 경로를 확인하고 OpenCV 중복 설치를 정리해야 합니다."
    )
PY

echo "[OK] 백업: $BACKUP_DIR"
echo "[NEXT] 서버를 Ctrl+C로 종료한 뒤 ./run_jetson.sh"
