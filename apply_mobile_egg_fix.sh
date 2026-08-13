#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/mobile_egg_${STAMP}"
mkdir -p "$BACKUP_DIR"

for FILE in static/js/pet_v3.js static/js/pet.js static/css/final_polish.css templates/index.html; do
  if [[ -f "$FILE" ]]; then
    mkdir -p "$BACKUP_DIR/$(dirname "$FILE")"
    cp -a "$FILE" "$BACKUP_DIR/$FILE"
  fi
done

python3 - <<'PY'
from pathlib import Path
import re


def replace_required(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise SystemExit(f"[FAIL] {label} 원본 블록을 찾지 못했습니다.")
    return text.replace(old, new, 1)


# 현재 FACE BEAT용 스크립트
v3_path = Path("static/js/pet_v3.js")
v3 = v3_path.read_text(encoding="utf-8")

if 'widgetIdleName="eggMove";' not in v3:
    v3 = replace_required(
        v3,
        '''function resumeIdleAll(){
  if(!petState)return;
  widgetIdleName=petState.avg_stat<35?"hurt":"idle";
  widgetPlayer.play(companionMode?"scan":widgetIdleName); gamePlayer.play(widgetIdleName); cursorPlayer.play(widgetIdleName);
}''',
        '''function resumeIdleAll(){
  if(!petState)return;
  if(petState.stage==="egg"){
    widgetIdleName="eggMove";
    widgetPlayer.play("eggMove"); gamePlayer.play("eggMove"); cursorPlayer.play("eggMove");
    return;
  }
  widgetIdleName=petState.avg_stat<35?"hurt":"idle";
  widgetPlayer.play(companionMode?"scan":widgetIdleName); gamePlayer.play(widgetIdleName); cursorPlayer.play(widgetIdleName);
}''',
        "pet_v3.js resumeIdleAll",
    )

if 'classList.toggle("pet-stage-egg",isEgg)' not in v3:
    v3 = replace_required(
        v3,
        '''function renderPet(){
  if(!petState)return;
  petQs("#pet-widget")?.classList.remove("pet-widget-loading");
  if(petState.stage==="egg"){''',
        '''function renderPet(){
  if(!petState)return;
  const isEgg=petState.stage==="egg";
  [petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>el?.classList.toggle("pet-stage-egg",isEgg));
  petQs("#pet-widget")?.classList.remove("pet-widget-loading");
  if(isEgg){''',
        "pet_v3.js renderPet",
    )

v3_path.write_text(v3, encoding="utf-8")

# 구버전 pet.js가 함께 있는 배포본도 동일하게 보호
legacy_path = Path("static/js/pet.js")
if legacy_path.exists():
    legacy = legacy_path.read_text(encoding="utf-8")
    if 'widgetIdleName = "eggMove";' not in legacy:
        legacy = replace_required(
            legacy,
            '''function resumeIdleAll() {
  if (!petState) return;
  widgetIdleName = petState.avg_stat < 35 ? "hurt" : "idle";
  const target = companionMode ? "scan" : widgetIdleName;
  widgetPlayer && widgetPlayer.play(target);
  gamePlayer && gamePlayer.play(widgetIdleName);
}''',
            '''function resumeIdleAll() {
  if (!petState) return;
  if (petState.stage === "egg") {
    widgetIdleName = "eggMove";
    widgetPlayer && widgetPlayer.play("eggMove");
    gamePlayer && gamePlayer.play("eggMove");
    return;
  }
  widgetIdleName = petState.avg_stat < 35 ? "hurt" : "idle";
  const target = companionMode ? "scan" : widgetIdleName;
  widgetPlayer && widgetPlayer.play(target);
  gamePlayer && gamePlayer.play(widgetIdleName);
}''',
            "pet.js resumeIdleAll",
        )
    if 'classList.toggle("pet-stage-egg", isEgg)' not in legacy:
        legacy = replace_required(
            legacy,
            '''function renderPet() {
  if (!petState) return;

  if (petState.stage === "egg") {''',
            '''function renderPet() {
  if (!petState) return;
  const isEgg = petState.stage === "egg";
  [widgetSpriteEl, gameSpriteEl].forEach((el) => el && el.classList.toggle("pet-stage-egg", isEgg));

  if (isEgg) {''',
            "pet.js renderPet",
        )
    legacy_path.write_text(legacy, encoding="utf-8")

css_path = Path("static/css/final_polish.css")
css = css_path.read_text(encoding="utf-8")
if "MOBILE-GAME-FIX-V2" not in css:
    css += r'''

/* EGG-STAGE-LOCK-V2: 부화 전에는 다른 이벤트가 inline 배경을 바꿔도 알만 표시 */
#pet-game-sprite.pet-stage-egg { background-image:url("/static/img/pet/egg/move.png") !important; background-size:480px 120px !important; background-repeat:no-repeat !important; }
#pet-widget-sprite.pet-stage-egg { background-image:url("/static/img/pet/egg/move.png") !important; background-size:192px 48px !important; background-repeat:no-repeat !important; }
#pet-cursor-sprite.pet-stage-egg { background-image:url("/static/img/pet/egg/move.png") !important; background-size:136px 34px !important; background-repeat:no-repeat !important; }

/* MOBILE-GAME-FIX-V2: 데스크톱 축소가 아닌 실제 모바일 재배치 */
@media (max-width:620px) {
  .topbar { height:auto; min-height:0; grid-template-columns:minmax(0,1fr); grid-template-rows:auto auto; gap:8px; padding:9px 12px 10px; }
  .brand { justify-self:center; font-size:13px; }
  .category-switch { justify-self:stretch; width:min(100%,420px); margin-inline:auto; display:grid; grid-template-columns:minmax(0,1fr) auto; overflow:visible; }
  .category-switch button { min-width:0; padding:8px 11px; font-size:10.5px; overflow:hidden; text-overflow:ellipsis; }
  .header-cta { display:none; }
  .pet-home-page { width:100%; max-width:none; padding:30px 14px 88px; }
  .pet-home-intro { text-align:center; }
  .pet-home-intro h1 { font-size:clamp(28px,9vw,38px); line-height:1.28; }
  .pet-home-intro > p:not(.eyebrow) { margin:12px auto 0; font-size:12px; line-height:1.65; }
  .pet-home-layout { grid-template-columns:minmax(0,1fr); gap:14px; margin-top:24px; }
  .pet-card,.pet-side,.pet-panel { min-width:0; }
  .pet-card { padding:20px 14px; border-radius:18px; }
  .pet-card-sprite-wrap { height:138px; }
  .pet-panel { padding:16px 14px; border-radius:16px; }
  .pet-panel .pet-stat-label { width:62px; }
  .pet-chip-row { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; }
  .pet-chip { width:100%; min-width:0; padding:10px 3px; font-size:10.5px; }
  .pet-panel-head { gap:8px; align-items:flex-start; }
  .pet-badge { flex:none; font-size:8px; }
  .pet-yoga-panel .primary-button { width:100%; min-width:0; }
  .pet-home-note,.pet-home-credit { margin-top:20px; font-size:9.5px; }
  .pet-popover { width:min(300px,calc(100vw - 20px)); max-height:calc(100vh - 100px); overflow:auto; }
}
'''
css_path.write_text(css, encoding="utf-8")

html_path = Path("templates/index.html")
html = html_path.read_text(encoding="utf-8")
html, css_count = re.subn(
    r'''(\{\{\s*url_for\('static',\s*filename='css/final_polish\.css'\)\s*\}\})(?:\?v=[^"\s<]*)?''',
    r'''\1?v=mobile-eggfix2''',
    html,
    count=1,
)
html, js_count = re.subn(
    r'''(\{\{\s*url_for\('static',\s*filename='js/pet_v3\.js'\)\s*\}\})(?:\?v=[^"\s<]*)?''',
    r'''\1?v=mobile-eggfix2''',
    html,
    count=1,
)
if css_count != 1 or js_count != 1:
    raise SystemExit("[FAIL] index.html의 CSS/JS 경로를 찾지 못했습니다.")
html_path.write_text(html, encoding="utf-8")

print("[OK] 모바일 반응형 + 알 단계 잠금 수정 완료")
PY

if command -v node >/dev/null 2>&1; then
  node --check static/js/pet_v3.js
  [[ ! -f static/js/pet.js ]] || node --check static/js/pet.js
fi

grep -n "pet-stage-egg\|MOBILE-GAME-FIX-V2" static/js/pet_v3.js static/css/final_polish.css
echo "[OK] 백업 위치: $BACKUP_DIR"
echo "[NEXT] 서버를 종료한 뒤 ./run_jetson.sh 로 다시 실행하세요."
