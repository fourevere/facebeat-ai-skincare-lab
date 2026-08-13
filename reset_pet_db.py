"""피부요정 진행 상태를 안전하게 백업한 뒤 초기 알 상태로 되돌립니다."""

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
    parser.add_argument("--all", action="store_true", help="모든 사용자의 펫 상태 초기화")
    parser.add_argument("--yes", action="store_true", help="확인 질문 없이 실행")
    args = parser.parse_args()

    database = args.db.expanduser().resolve()
    if not database.exists():
        print(f"DB가 아직 없습니다. 다음 서버 실행 시 새 알 상태로 생성됩니다: {database}")
        return 0
    if not args.yes:
        scope = "전체 사용자" if args.all else f"subject_id={args.subject!r}"
        print(f"대상: {database}\n범위: {scope}")
        print("서버를 먼저 종료한 뒤 `python reset_pet_db.py --yes`로 다시 실행하세요.")
        return 1

    backup_dir = database.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
    print("서버를 다시 실행하고 페이지를 새로고침하면 알 단계부터 시작합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
