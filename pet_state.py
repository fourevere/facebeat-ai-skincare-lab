"""피부요정(다마고치) 상태 저장소.

skin_results_db.py와 같은 패턴(SQLite, WAL)을 사용합니다.
현재는 Jetson 키오스크 형태(단일 사용자)를 가정해 subject_id 기본값을 씁니다.
나중에 로그인/기기별 구분이 필요해지면 subject_id만 실제 값으로 넘기면 됩니다.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

HATCH_THRESHOLD = 3
DECAY_PER_DAY = 4
DECAY_CAP = 30

DEFAULT_STATS = {"hydration": 50, "oilBalance": 50, "calm": 50, "glow": 50}
DEFAULT_TODAY = {"cleanse": False, "sunscreen": False, "moisturize": False, "yoga": False}

CHECKIN_EFFECTS = {
    "cleanse": {"calm": 3, "oilBalance": 2},
    "sunscreen": {"calm": 2, "glow": 1},
    "moisturize": {"hydration": 4, "glow": 1},
}


def _today() -> str:
    return date.today().isoformat()


def _clamp(value: float) -> int:
    return max(0, min(100, round(value)))


class PetStateDB:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.database_path), timeout=15.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pet_state (
                    subject_id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL DEFAULT 'egg',
                    hatch_checkin_count INTEGER NOT NULL DEFAULT 0,
                    hatched_at TEXT,
                    stats_json TEXT NOT NULL,
                    today_json TEXT NOT NULL,
                    last_visit_date TEXT,
                    streak INTEGER NOT NULL DEFAULT 0,
                    streak_bumped_today INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "subject_id": row["subject_id"],
            "stage": row["stage"],
            "hatch_checkin_count": row["hatch_checkin_count"],
            "hatched_at": row["hatched_at"],
            "stats": json.loads(row["stats_json"]),
            "today": json.loads(row["today_json"]),
            "last_visit_date": row["last_visit_date"],
            "streak": row["streak"],
            "streak_bumped_today": bool(row["streak_bumped_today"]),
        }

    def _get_or_create(self, connection: sqlite3.Connection, subject_id: str) -> dict[str, Any]:
        row = connection.execute(
            "SELECT * FROM pet_state WHERE subject_id = ?", (subject_id,)
        ).fetchone()
        if row is not None:
            return self._row_to_dict(row)

        fresh = {
            "subject_id": subject_id,
            "stage": "egg",
            "hatch_checkin_count": 0,
            "hatched_at": None,
            "stats": dict(DEFAULT_STATS),
            "today": dict(DEFAULT_TODAY),
            "last_visit_date": None,
            "streak": 0,
            "streak_bumped_today": False,
        }
        self._save(connection, fresh)
        return fresh

    def _save(self, connection: sqlite3.Connection, pet: dict[str, Any]) -> None:
        connection.execute(
            """
            INSERT INTO pet_state (
                subject_id, stage, hatch_checkin_count, hatched_at,
                stats_json, today_json, last_visit_date, streak,
                streak_bumped_today, updated_at
            ) VALUES (
                :subject_id, :stage, :hatch_checkin_count, :hatched_at,
                :stats_json, :today_json, :last_visit_date, :streak,
                :streak_bumped_today, CURRENT_TIMESTAMP
            )
            ON CONFLICT(subject_id) DO UPDATE SET
                stage = excluded.stage,
                hatch_checkin_count = excluded.hatch_checkin_count,
                hatched_at = excluded.hatched_at,
                stats_json = excluded.stats_json,
                today_json = excluded.today_json,
                last_visit_date = excluded.last_visit_date,
                streak = excluded.streak,
                streak_bumped_today = excluded.streak_bumped_today,
                updated_at = CURRENT_TIMESTAMP
            """,
            {
                "subject_id": pet["subject_id"],
                "stage": pet["stage"],
                "hatch_checkin_count": pet["hatch_checkin_count"],
                "hatched_at": pet["hatched_at"],
                "stats_json": json.dumps(pet["stats"]),
                "today_json": json.dumps(pet["today"]),
                "last_visit_date": pet["last_visit_date"],
                "streak": pet["streak"],
                "streak_bumped_today": int(pet["streak_bumped_today"]),
            },
        )

    def _apply_daily_decay(self, pet: dict[str, Any]) -> dict[str, Any]:
        today = _today()
        if pet["last_visit_date"] == today:
            return pet
        if pet["last_visit_date"] and pet["stage"] == "pet":
            prev = date.fromisoformat(pet["last_visit_date"])
            days_missed = (date.today() - prev).days
            if days_missed > 0:
                decay = min(days_missed * DECAY_PER_DAY, DECAY_CAP)
                for key in pet["stats"]:
                    pet["stats"][key] = _clamp(pet["stats"][key] - decay)
                if days_missed > 1:
                    pet["streak"] = 0
        pet["last_visit_date"] = today
        pet["today"] = dict(DEFAULT_TODAY)
        pet["streak_bumped_today"] = False
        return pet

    def _bump_streak(self, pet: dict[str, Any]) -> None:
        if not pet["streak_bumped_today"]:
            pet["streak"] += 1
            pet["streak_bumped_today"] = True

    def _with_computed(self, pet: dict[str, Any]) -> dict[str, Any]:
        stats = pet["stats"]
        avg = sum(stats.values()) / len(stats)
        if avg < 40:
            growth_stage = "새싹"
        elif avg < 70:
            growth_stage = "성장"
        else:
            growth_stage = "완성형"
        return {
            **pet,
            "avg_stat": round(avg, 1),
            "growth_stage_label": growth_stage,
            "hatch_threshold": HATCH_THRESHOLD,
        }

    def get(self, subject_id: str = "local") -> dict[str, Any]:
        with self._connect() as connection:
            pet = self._get_or_create(connection, subject_id)
            pet = self._apply_daily_decay(pet)
            self._save(connection, pet)
            return self._with_computed(pet)

    def checkin(self, key: str, subject_id: str = "local") -> dict[str, Any]:
        if key not in CHECKIN_EFFECTS:
            raise ValueError(f"알 수 없는 체크인 항목: {key}")
        with self._connect() as connection:
            pet = self._get_or_create(connection, subject_id)
            pet = self._apply_daily_decay(pet)

            just_hatched = False
            if pet["today"].get(key):
                self._save(connection, pet)
                return {**self._with_computed(pet), "just_hatched": False, "already_done": True}

            pet["today"][key] = True

            if pet["stage"] == "egg":
                pet["hatch_checkin_count"] += 1
                self._bump_streak(pet)
                if pet["hatch_checkin_count"] >= HATCH_THRESHOLD:
                    pet["stage"] = "pet"
                    pet["hatched_at"] = _today()
                    just_hatched = True
            else:
                effect = CHECKIN_EFFECTS[key]
                for stat_key, delta in effect.items():
                    pet["stats"][stat_key] = _clamp(pet["stats"][stat_key] + delta)
                self._bump_streak(pet)

            self._save(connection, pet)
            return {**self._with_computed(pet), "just_hatched": just_hatched, "already_done": False}

    def yoga_complete(self, subject_id: str = "local") -> dict[str, Any]:
        with self._connect() as connection:
            pet = self._get_or_create(connection, subject_id)
            pet = self._apply_daily_decay(pet)

            if pet["stage"] != "pet" or pet["today"].get("yoga"):
                self._save(connection, pet)
                return {**self._with_computed(pet), "already_done": True}

            pet["today"]["yoga"] = True
            pet["stats"]["glow"] = _clamp(pet["stats"]["glow"] + 8)
            pet["stats"]["calm"] = _clamp(pet["stats"]["calm"] + 3)
            self._bump_streak(pet)

            self._save(connection, pet)
            return {**self._with_computed(pet), "already_done": False}
