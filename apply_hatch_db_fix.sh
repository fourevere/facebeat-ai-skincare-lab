#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/hatch_db_${STAMP}"
mkdir -p "$BACKUP_DIR"
for FILE in static/js/pet_v3.js static/js/pet.js templates/index.html reset_pet_db.py; do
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
        raise SystemExit(f"[FAIL] {label} 위치를 찾지 못했습니다.")
    return text.replace(old, new, 1)


v3_path = Path("static/js/pet_v3.js")
v3 = v3_path.read_text(encoding="utf-8")
v3_unlock = '[petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>el?.classList.remove("pet-stage-egg"));'
if v3_unlock not in v3:
    v3 = replace_required(
        v3,
        '''function playHatchSequence(){
  const players=[widgetPlayer,gamePlayer,cursorPlayer];''',
        f'''function playHatchSequence(){{
  {v3_unlock}
  const players=[widgetPlayer,gamePlayer,cursorPlayer];''',
        "pet_v3.js playHatchSequence",
    )
v3_path.write_text(v3, encoding="utf-8")

legacy_path = Path("static/js/pet.js")
if legacy_path.exists():
    legacy = legacy_path.read_text(encoding="utf-8")
    legacy_unlock = '[widgetSpriteEl, gameSpriteEl].forEach((el) => el && el.classList.remove("pet-stage-egg"));'
    if legacy_unlock not in legacy:
        legacy = replace_required(
            legacy,
            '''function playHatchSequence() {
  const players = [widgetPlayer, gamePlayer].filter(Boolean);''',
            f'''function playHatchSequence() {{
  {legacy_unlock}
  const players = [widgetPlayer, gamePlayer].filter(Boolean);''',
            "pet.js playHatchSequence",
        )
    legacy_path.write_text(legacy, encoding="utf-8")

html_path = Path("templates/index.html")
html = html_path.read_text(encoding="utf-8")
html, count = re.subn(
    r'''(\{\{\s*url_for\('static',\s*filename='js/pet_v3\.js'\)\s*\}\})(?:\?v=[^"\s<]*)?''',
    r'''\1?v=hatch-dbfix3''',
    html,
    count=1,
)
if count != 1:
    raise SystemExit("[FAIL] index.html의 pet_v3.js 경로를 찾지 못했습니다.")
html_path.write_text(html, encoding="utf-8")

reset_code = '''"""피부요정 상태를 백업한 뒤 초기 알 상태로 되돌립니다."""
from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB = Path(os.getenv("PET_DB_PATH", BASE_DIR / "data" / "pet_state.sqlite3")).expanduser()


def main() -> int:
    parser = argparse.ArgumentParser(description="LUMI 피부요정 DB 초기화")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--subject", default="local", help="초기화할 subject_id")
    parser.add_argument("--all", action="store_true", help="모든 사용자 상태 초기화")
    parser.add_argument("--yes", action="store_true", help="확인 없이 실행")
    args = parser.parse_args()

    database = args.db.expanduser().resolve()
    if not database.exists():
        print(f"DB가 없습니다. 서버 실행 시 새 알 상태로 생성됩니다: {database}")
        return 0

    scope = "전체 사용자" if args.all else f"subject_id={args.subject!r}"
    if not args.yes:
        print(f"대상: {database}\\n범위: {scope}")
        print("서버를 먼저 종료한 뒤 --yes를 붙여 다시 실행하세요.")
        return 1

    backup_dir = database.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = backup_dir / f"{database.stem}_{stamp}.sqlite3"

    with sqlite3.connect(database) as source, sqlite3.connect(backup) as target:
        source.execute("PRAGMA wal_checkpoint(FULL)")
        source.backup(target)
        if args.all:
            deleted = source.execute("DELETE FROM pet_state").rowcount
        else:
            deleted = source.execute(
                "DELETE FROM pet_state WHERE subject_id = ?", (args.subject,)
            ).rowcount

    print(f"백업: {backup}")
    print(f"초기화 완료: {deleted}개 상태 삭제")
    print("서버를 다시 실행하고 새로고침하면 알 단계부터 시작합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
Path("reset_pet_db.py").write_text(reset_code, encoding="utf-8")
print("[OK] 부화 애니메이션 + DB 초기화 도구 복구 완료")
PY

if command -v node >/dev/null 2>&1; then
  node --check static/js/pet_v3.js
  [[ ! -f static/js/pet.js ]] || node --check static/js/pet.js
fi
python3 -m py_compile reset_pet_db.py

echo "[OK] 백업 위치: $BACKUP_DIR"
echo "[RESET] 서버 종료 후: python3 reset_pet_db.py --yes"
echo "[RUN] ./run_jetson.sh"
