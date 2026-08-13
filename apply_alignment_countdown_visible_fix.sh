#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"
FILES=(static/js/pet_v3.js static/css/game_v3.css templates/index.html)
for FILE in "${FILES[@]}"; do [[ -f "$FILE" ]] || { echo "[FAIL] 파일 없음: $FILE"; exit 1; }; done

grep -q 'ALIGN_MS=3000' static/js/pet_v3.js || {
  echo "[FAIL] 먼저 apply_face_alignment_big_o_fix.sh를 적용하세요."
  exit 1
}

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/alignment_countdown_${STAMP}"
for FILE in "${FILES[@]}"; do mkdir -p "$BACKUP_DIR/$(dirname "$FILE")"; cp -a "$FILE" "$BACKUP_DIR/$FILE"; done

python3 - <<'PY'
from pathlib import Path
import re

js_path = Path("static/js/pet_v3.js")
js = js_path.read_text(encoding="utf-8")

js = js.replace(
    'guide.hidden=false;petQs(".pet-yoga-modal")',
    'guide.hidden=false;guide.classList.add("show");guide.style.display="flex";petQs(".pet-yoga-modal")',
    1,
)
js = js.replace(
    'guide.hidden=false;guide.classList.add("show");',
    'guide.hidden=false;guide.classList.add("show");guide.style.display="flex";',
)
for old_timer in ("READY", "3.0"):
    js = js.replace(
        f'petQs(".pet-yoga-modal")?.classList.add("is-aligning");petQs("#pet-yoga-step").textContent="ALIGN";petQs("#pet-raid-timer").textContent="{old_timer}";',
        'petQs(".pet-yoga-modal")?.classList.add("is-aligning");petQs("#pet-yoga-step").textContent="ALIGN · 3초 정면 유지";petQs("#pet-raid-timer").textContent="3.0";',
    )
js = js.replace(
    'countdown.textContent=remaining>0?String(Math.max(1,Math.ceil(remaining/1000))):"GO";',
    'countdown.textContent=remaining>0?String(Math.max(1,Math.ceil(remaining/1000))):"GO";\n      petQs("#pet-raid-timer").textContent=(remaining/1000).toFixed(1);',
    1,
)
js = js.replace(
    'currentRaid.phase="ready";guide.hidden=true;',
    'currentRaid.phase="ready";guide.classList.remove("show");guide.style.display="";guide.hidden=true;',
    1,
)
js = js.replace(
    'guide.classList.remove("show");guide.hidden=true;',
    'guide.classList.remove("show");guide.style.display="";guide.hidden=true;',
)
js = js.replace(
    'oval.classList.remove("ready");hintEl.textContent=problem;countdown.textContent="3";',
    'oval.classList.remove("ready");hintEl.textContent=problem;countdown.textContent="3";petQs("#pet-raid-timer").textContent="3.0";',
    1,
)
js = js.replace(
    'petQs("#pet-face-align").hidden=true;petQs("#pet-face-oval")',
    'petQs("#pet-face-align").classList.remove("show");petQs("#pet-face-align").style.display="";petQs("#pet-face-align").hidden=true;petQs("#pet-face-oval")',
)
js = js.replace(
    'petQs("#pet-raid-timer").textContent="READY";petQs("#pet-yoga-target").textContent="얼굴 정렬 준비 중...";',
    'petQs("#pet-face-align").hidden=false;petQs("#pet-face-align").classList.add("show");petQs("#pet-face-align").style.display="flex";petQs("#pet-face-countdown").textContent="3";petQs("#pet-face-hint").textContent="카메라 준비 중 · 얼굴을 타원 안에 맞춰주세요";petQs("#pet-raid-timer").textContent="3.0";petQs("#pet-yoga-target").textContent="얼굴 정렬 준비 중...";',
    1,
)
js = js.replace(
    '}catch(error){petQs("#pet-face-align").hidden=true;',
    '}catch(error){petQs("#pet-face-align").classList.remove("show");petQs("#pet-face-align").style.display="";petQs("#pet-face-align").hidden=true;',
    1,
)

# 이미 일부가 적용된 상태도 정규화
js = js.replace(
    'guide.hidden=false;guide.classList.add("show");guide.style.display="flex";guide.style.display="flex";',
    'guide.hidden=false;guide.classList.add("show");guide.style.display="flex";',
)
if 'style.display="flex"' not in js or 'ALIGN · 3초 정면 유지' not in js:
    raise SystemExit("[FAIL] 카운트다운 강제 표시 적용에 실패했습니다.")
js_path.write_text(js, encoding="utf-8")

css_path = Path("static/css/game_v3.css")
css = css_path.read_text(encoding="utf-8")
if ".pet-face-align.show" not in css:
    css += '\n.pet-face-align.show { display:flex !important; visibility:visible !important; opacity:1 !important; }\n'
css_path.write_text(css, encoding="utf-8")

html_path = Path("templates/index.html")
html = html_path.read_text(encoding="utf-8")
for filename in ("css/game_v3.css", "js/pet_v3.js"):
    pattern = rf'''(\{{\{{\s*url_for\('static',\s*filename='{re.escape(filename)}'\)\s*\}}\}})(?:\?v=[^"\s<]*)?'''
    html, count = re.subn(pattern, r'\1?v=align-countdown-visible6', html, count=1)
    if count != 1:
        raise SystemExit(f"[FAIL] 자산 경로를 찾지 못했습니다: {filename}")
html_path.write_text(html, encoding="utf-8")
print("[OK] 3초 정렬 카운트다운 강제 표시 적용")
PY

if command -v node >/dev/null 2>&1; then node --check static/js/pet_v3.js; fi

echo "[OK] 백업: $BACKUP_DIR"
echo "[NEXT] 서버를 Ctrl+C로 종료한 뒤 ./run_jetson.sh"


