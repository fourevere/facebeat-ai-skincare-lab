#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/hatch_visible_${STAMP}"
mkdir -p "$BACKUP_DIR"
for FILE in static/js/pet_v3.js static/css/final_polish.css templates/index.html; do
  [[ -f "$FILE" ]] || { echo "[FAIL] 파일 없음: $FILE"; exit 1; }
  mkdir -p "$BACKUP_DIR/$(dirname "$FILE")"
  cp -a "$FILE" "$BACKUP_DIR/$FILE"
done

python3 - <<'PY'
from pathlib import Path
import re

js_path = Path("static/js/pet_v3.js")
js = js_path.read_text(encoding="utf-8")

# 깨짐 1초 + 부화 1초로 늘림
js = js.replace('eggCrack:{src:"/static/img/pet/egg/crack.png",frames:4,fps:8,loop:false},',
                'eggCrack:{src:"/static/img/pet/egg/crack.png",frames:4,fps:4,loop:false},')
js = js.replace('eggHatch:{src:"/static/img/pet/egg/hatch.png",frames:4,fps:8,loop:false},',
                'eggHatch:{src:"/static/img/pet/egg/hatch.png",frames:4,fps:4,loop:false},')

if "hatchInProgress=false" not in js:
    js = js.replace(
        'let petState=null, companionMode=false, widgetIdleName="idle";',
        'let petState=null, companionMode=false, widgetIdleName="idle", hatchInProgress=false;',
        1,
    )

# just_hatched 플래그가 없는 구버전 백엔드에서도 egg -> pet 전환으로 감지
js = js.replace(
    'if(wasEgg&&data.just_hatched)playHatchSequence();',
    'if(wasEgg&&data.stage==="pet")playHatchSequence();',
    1,
)

new_hatch = '''function playHatchSequence(){
  if(hatchInProgress)return;
  hatchInProgress=true;
  const card=petQs(".pet-card");
  card?.classList.add("pet-is-hatching");
  petQs("#pet-game-stage-label").textContent="부화 중...";
  petQs("#pet-game-msg").textContent="알이 흔들리고 있어요!";
  document.querySelectorAll("[data-checkin]").forEach((button)=>{button.disabled=true;});
  [petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>el?.classList.remove("pet-stage-egg"));
  const players=[widgetPlayer,gamePlayer,cursorPlayer]; let left=players.length;
  const finish=()=>{left--;if(!left){hatchInProgress=false;card?.classList.remove("pet-is-hatching");renderPet();}};
  players.forEach(player=>player.play("eggCrack",{onComplete:()=>player.play("eggHatch",{onComplete:finish})}));
}'''

pattern = r'function playHatchSequence\(\)\{.*?\n\}'
js, count = re.subn(pattern, new_hatch, js, count=1, flags=re.S)
if count != 1:
    raise SystemExit("[FAIL] playHatchSequence 함수를 찾지 못했습니다.")

js = re.sub(
    r'function resumeIdleAll\(\)\{\s*if\(!petState(?:\|\|hatchInProgress)?\)return;',
    'function resumeIdleAll(){\n  if(!petState||hatchInProgress)return;',
    js,
    count=1,
)
js = re.sub(
    r'function renderPet\(\)\{\s*if\(!petState(?:\|\|hatchInProgress)?\)return;',
    'function renderPet(){\n  if(!petState||hatchInProgress)return;',
    js,
    count=1,
)

required = [
    'if(wasEgg&&data.stage==="pet")',
    'if(!petState||hatchInProgress)return;',
    'card?.classList.add("pet-is-hatching")',
    'player.play("eggCrack"',
    'player.play("eggHatch"',
]
for token in required:
    if token not in js:
        raise SystemExit(f"[FAIL] 수정 확인 실패: {token}")
js_path.write_text(js, encoding="utf-8")

css_path = Path("static/css/final_polish.css")
css = css_path.read_text(encoding="utf-8")
if "HATCH-VISIBLE-FIX-V4" not in css:
    css += '''

/* HATCH-VISIBLE-FIX-V4: 부화 2초 동안 카드 강조 */
.pet-card.pet-is-hatching { border-color:#9b6bc9; box-shadow:0 0 0 4px rgba(155,107,201,.12),0 18px 42px rgba(92,51,140,.16); }
.pet-card.pet-is-hatching .pet-card-sprite-wrap { animation:pet-hatch-shake .42s ease-in-out infinite; }
@keyframes pet-hatch-shake { 0%,100%{transform:translateX(0) rotate(0)} 25%{transform:translateX(-4px) rotate(-1deg)} 75%{transform:translateX(4px) rotate(1deg)} }
'''
css_path.write_text(css, encoding="utf-8")

html_path = Path("templates/index.html")
html = html_path.read_text(encoding="utf-8")
for filename in ("css/final_polish.css", "js/pet_v3.js"):
    pattern = rf'''(\{{\{{\s*url_for\('static',\s*filename='{re.escape(filename)}'\)\s*\}}\}})(?:\?v=[^"\s<]*)?'''
    html, count = re.subn(pattern, r'\1?v=hatch-visible4', html, count=1)
    if count != 1:
        raise SystemExit(f"[FAIL] index.html 경로를 찾지 못했습니다: {filename}")
html_path.write_text(html, encoding="utf-8")
print("[OK] 부화 애니메이션 표시 수정 완료")
PY

if command -v node >/dev/null 2>&1; then
  node --check static/js/pet_v3.js
fi

echo "[OK] 백업: $BACKUP_DIR"
echo "[NEXT] 서버 종료 후 DB 초기화 및 재실행:"
echo "       python3 reset_pet_db.py --yes"
echo "       ./run_jetson.sh"
