"""LUMI 피부요정 상태 + FACE BEAT 레이드 성장 기록."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

HATCH_THRESHOLD = 3
DECAY_PER_DAY = 4
DECAY_CAP = 30
XP_PER_LEVEL = 120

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

    @contextmanager
    def _session(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._session() as connection:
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
                    xp INTEGER NOT NULL DEFAULT 0,
                    coins INTEGER NOT NULL DEFAULT 0,
                    total_yoga INTEGER NOT NULL DEFAULT 0,
                    best_score INTEGER NOT NULL DEFAULT 0,
                    achievements_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # v2 DB도 그대로 열 수 있게 누락 컬럼만 비파괴 마이그레이션합니다.
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(pet_state)")}
            migrations = {
                "xp": "INTEGER NOT NULL DEFAULT 0",
                "coins": "INTEGER NOT NULL DEFAULT 0",
                "total_yoga": "INTEGER NOT NULL DEFAULT 0",
                "best_score": "INTEGER NOT NULL DEFAULT 0",
                "achievements_json": "TEXT NOT NULL DEFAULT '[]'",
            }
            for name, definition in migrations.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE pet_state ADD COLUMN {name} {definition}")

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
            "xp": row["xp"],
            "coins": row["coins"],
            "total_yoga": row["total_yoga"],
            "best_score": row["best_score"],
            "achievements": json.loads(row["achievements_json"]),
        }

    def _fresh(self, subject_id: str) -> dict[str, Any]:
        return {
            "subject_id": subject_id,
            "stage": "egg",
            "hatch_checkin_count": 0,
            "hatched_at": None,
            "stats": dict(DEFAULT_STATS),
            "today": dict(DEFAULT_TODAY),
            "last_visit_date": None,
            "streak": 0,
            "streak_bumped_today": False,
            "xp": 0,
            "coins": 0,
            "total_yoga": 0,
            "best_score": 0,
            "achievements": [],
        }

    def _get_or_create(self, connection: sqlite3.Connection, subject_id: str) -> dict[str, Any]:
        row = connection.execute("SELECT * FROM pet_state WHERE subject_id = ?", (subject_id,)).fetchone()
        if row is not None:
            return self._row_to_dict(row)
        pet = self._fresh(subject_id)
        self._save(connection, pet)
        return pet

    def _save(self, connection: sqlite3.Connection, pet: dict[str, Any]) -> None:
        connection.execute(
            """
            INSERT INTO pet_state (
                subject_id, stage, hatch_checkin_count, hatched_at,
                stats_json, today_json, last_visit_date, streak,
                streak_bumped_today, xp, coins, total_yoga, best_score,
                achievements_json, updated_at
            ) VALUES (
                :subject_id, :stage, :hatch_checkin_count, :hatched_at,
                :stats_json, :today_json, :last_visit_date, :streak,
                :streak_bumped_today, :xp, :coins, :total_yoga, :best_score,
                :achievements_json, CURRENT_TIMESTAMP
            )
            ON CONFLICT(subject_id) DO UPDATE SET
                stage=excluded.stage, hatch_checkin_count=excluded.hatch_checkin_count,
                hatched_at=excluded.hatched_at, stats_json=excluded.stats_json,
                today_json=excluded.today_json, last_visit_date=excluded.last_visit_date,
                streak=excluded.streak, streak_bumped_today=excluded.streak_bumped_today,
                xp=excluded.xp, coins=excluded.coins, total_yoga=excluded.total_yoga,
                best_score=excluded.best_score, achievements_json=excluded.achievements_json,
                updated_at=CURRENT_TIMESTAMP
            """,
            {
                **pet,
                "stats_json": json.dumps(pet["stats"]),
                "today_json": json.dumps(pet["today"]),
                "achievements_json": json.dumps(pet["achievements"]),
                "streak_bumped_today": int(pet["streak_bumped_today"]),
            },
        )

    def _apply_daily_decay(self, pet: dict[str, Any]) -> dict[str, Any]:
        today = _today()
        if pet["last_visit_date"] == today:
            return pet
        if pet["last_visit_date"] and pet["stage"] == "pet":
            days_missed = (date.today() - date.fromisoformat(pet["last_visit_date"])).days
            if days_missed > 0:
                decay = min(days_missed * DECAY_PER_DAY, DECAY_CAP)
                pet["stats"] = {key: _clamp(value - decay) for key, value in pet["stats"].items()}
                if days_missed > 1:
                    pet["streak"] = 0
        pet["last_visit_date"] = today
        pet["today"] = dict(DEFAULT_TODAY)
        pet["streak_bumped_today"] = False
        return pet

    @staticmethod
    def _bump_streak(pet: dict[str, Any]) -> None:
        if not pet["streak_bumped_today"]:
            pet["streak"] += 1
            pet["streak_bumped_today"] = True

    def _unlock_achievements(self, pet: dict[str, Any], victory: bool = False) -> list[str]:
        unlocked: list[str] = []
        checks = {
            "first_yoga": pet["total_yoga"] >= 1,
            "boss_slayer": victory,
            "score_1000": pet["best_score"] >= 1000,
            "streak_7": pet["streak"] >= 7,
        }
        for key, achieved in checks.items():
            if achieved and key not in pet["achievements"]:
                pet["achievements"].append(key)
                unlocked.append(key)
        return unlocked

    def _with_computed(self, pet: dict[str, Any]) -> dict[str, Any]:
        avg = sum(pet["stats"].values()) / len(pet["stats"])
        growth = "새싹" if avg < 40 else "성장" if avg < 70 else "완성형"
        level = pet["xp"] // XP_PER_LEVEL + 1
        return {
            **pet,
            "avg_stat": round(avg, 1),
            "growth_stage_label": growth,
            "hatch_threshold": HATCH_THRESHOLD,
            "level": level,
            "level_xp": pet["xp"] % XP_PER_LEVEL,
            "next_level_xp": XP_PER_LEVEL,
        }

    def get(self, subject_id: str = "local") -> dict[str, Any]:
        with self._session() as connection:
            pet = self._apply_daily_decay(self._get_or_create(connection, subject_id))
            self._save(connection, pet)
            return self._with_computed(pet)

    def checkin(self, key: str, subject_id: str = "local") -> dict[str, Any]:
        if key not in CHECKIN_EFFECTS:
            raise ValueError(f"알 수 없는 체크인 항목: {key}")
        with self._session() as connection:
            pet = self._apply_daily_decay(self._get_or_create(connection, subject_id))
            if pet["today"].get(key):
                self._save(connection, pet)
                return {**self._with_computed(pet), "just_hatched": False, "already_done": True}
            pet["today"][key] = True
            just_hatched = False
            if pet["stage"] == "egg":
                pet["hatch_checkin_count"] += 1
                self._bump_streak(pet)
                if pet["hatch_checkin_count"] >= HATCH_THRESHOLD:
                    pet["stage"] = "pet"
                    pet["hatched_at"] = _today()
                    just_hatched = True
            else:
                for stat_key, delta in CHECKIN_EFFECTS[key].items():
                    pet["stats"][stat_key] = _clamp(pet["stats"][stat_key] + delta)
                pet["xp"] += 8
                pet["coins"] += 3
                self._bump_streak(pet)
            unlocked = self._unlock_achievements(pet)
            self._save(connection, pet)
            return {
                **self._with_computed(pet), "just_hatched": just_hatched,
                "already_done": False, "unlocked": unlocked,
            }

    def yoga_complete(
        self, score: int = 0, actions: int = 0, victory: bool = False,
        subject_id: str = "local",
    ) -> dict[str, Any]:
        with self._session() as connection:
            pet = self._apply_daily_decay(self._get_or_create(connection, subject_id))
            if pet["stage"] != "pet":
                self._save(connection, pet)
                return {**self._with_computed(pet), "already_done": True, "reward": {"xp": 0, "coins": 0}}

            first_today = not pet["today"].get("yoga")
            pet["today"]["yoga"] = True
            pet["total_yoga"] += 1
            pet["best_score"] = max(pet["best_score"], score)
            earned_xp = min(actions, 60) * 3 + (30 if victory else 0) + (30 if first_today else 0)
            earned_coins = min(actions, 60) * 2 + (20 if victory else 0) + (15 if first_today else 0)
            pet["xp"] += earned_xp
            pet["coins"] += earned_coins
            if first_today:
                pet["stats"]["glow"] = _clamp(pet["stats"]["glow"] + 8)
                pet["stats"]["calm"] = _clamp(pet["stats"]["calm"] + 3)
                self._bump_streak(pet)
            unlocked = self._unlock_achievements(pet, victory=victory)
            self._save(connection, pet)
            return {
                **self._with_computed(pet),
                "already_done": not first_today,
                "reward": {"xp": earned_xp, "coins": earned_coins},
                "unlocked": unlocked,
            }
