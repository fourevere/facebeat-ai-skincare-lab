"""Survey configuration: questions, and how answers become ingredient filters.

The form asks about groups ("fragrance"), never about individual ingredients,
because users recognise "향이 있는 제품" but not "리모넨".  Expanding a group into
concrete ingredient keys happens here, driven by ``config/survey.yaml``, so
adding a newly labelled irritant never changes the questionnaire.

Safety exclusions are kept separate from preference exclusions: a preference may
be relaxed when too few candidates survive, a safety exclusion may not.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cosmetic.common.paths import CONFIG_DIR
from cosmetic.recommender.schema import UserPreferences

SURVEY_CONFIG_FILE = CONFIG_DIR / "survey.yaml"


@lru_cache(maxsize=1)
def load_survey_config(path: Path | None = None) -> dict[str, Any]:
    """Read and cache the survey definition."""

    target = path or SURVEY_CONFIG_FILE
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def avoid_group_ingredients(
    groups: Iterable[str], config: Mapping[str, Any] | None = None
) -> frozenset[str]:
    """Ingredient keys excluded by the chosen preference groups."""

    settings = config or load_survey_config()
    table = settings.get("avoid_groups", {})
    keys: set[str] = set()
    for group in groups:
        entry = table.get(group)
        if entry is None:
            raise KeyError(f"unknown avoid group: {group}")
        keys.update(entry.get("ingredients", ()))
    return frozenset(keys)


def safety_ingredients(
    reasons: Iterable[str], config: Mapping[str, Any] | None = None
) -> frozenset[str]:
    """Ingredient keys excluded for safety, which are never relaxed."""

    settings = config or load_survey_config()
    table = settings.get("safety_exclusions", {})
    keys: set[str] = set()
    for reason in reasons:
        entry = table.get(reason)
        if entry is None:
            raise KeyError(f"unknown safety reason: {reason}")
        keys.update(entry.get("ingredients", ()))
    return frozenset(keys)


def excluded_ingredients(
    prefs: UserPreferences, config: Mapping[str, Any] | None = None
) -> dict[str, frozenset[str]]:
    """Split exclusions by whether they may be relaxed.

    Returned as two sets rather than one so the relaxation step in the rule
    engine cannot accidentally drop a safety exclusion.
    """

    settings = config or load_survey_config()
    return {
        "preference": avoid_group_ingredients(prefs.avoid_groups, settings),
        "safety": safety_ingredients(prefs.safety_reasons(), settings),
    }


def relaxation_policy(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Thresholds and which conditions may be loosened when candidates run out."""

    settings = config or load_survey_config()
    return dict(settings.get("relaxation", {}))


def questions(config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The questionnaire, for rendering the form."""

    settings = config or load_survey_config()
    return list(settings.get("questions", []))
