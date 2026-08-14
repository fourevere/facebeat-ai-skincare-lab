"""Synthetic ``SkinProfile`` cases for offline rule-engine verification.

Three measured axes at three levels give 27 combinations — small enough that a
person can read every recommendation the engine produces and say whether it is
sensible.  That reviewability is the main reason the engine is rule-based, so
the matrix is generated rather than hand-written to guarantee it stays complete.

Expectations are stored as *properties* (which ingredients should or should not
be favoured) instead of product ids, so the fixtures survive new crawls and
relabelled ingredients without churning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

from cosmetic.recommender.schema import SkinProfile

#: Representative value for each bucket.
LEVEL_VALUES: dict[str, float] = {"low": 0.1, "mid": 0.5, "high": 0.9}

FIXTURE_MODEL_VERSION = "synthetic-fixture-1.0"
FIXTURE_CAPTURED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)

#: Ingredients whose direction is unambiguous enough to assert on.
DRY_MARKERS = ("세라마이드엔피", "스쿠알란", "시어버터", "콜레스테롤")
OILY_MARKERS = ("살리실릭애씨드", "징크피씨에이", "흰버드나무껍질추출물")
ACNE_MARKERS = ("살리실릭애씨드", "티트리잎추출물", "약모밀추출물", "징크피씨에이")
PIGMENT_MARKERS = ("알부틴", "트라넥사믹애씨드", "나이아신아마이드", "아스코빅애씨드")
REDNESS_MARKERS = ("마데카소사이드", "병풀추출물", "판테놀", "알란토인")
IRRITANT_MARKERS = ("향료", "변성알코올", "리모넨", "리날룰")


def build_profile(oiliness: str, acne: str, pigment: str) -> SkinProfile:
    """One synthetic profile for the given bucket triple."""

    return SkinProfile(
        model_version=FIXTURE_MODEL_VERSION,
        captured_at=FIXTURE_CAPTURED_AT,
        image_quality=0.9,
        oiliness=LEVEL_VALUES[oiliness],
        acne=LEVEL_VALUES[acne],
        pigment=LEVEL_VALUES[pigment],
    )


def _expectations(oiliness: str, acne: str, pigment: str) -> dict[str, Any]:
    """What a sensible engine must do for this case.

    Only assertions that follow directly from the axis definitions are encoded.
    Anything requiring judgement is left to human review of the result table.
    """

    should: list[str] = []
    should_not: list[str] = []

    if oiliness == "low":
        should += list(DRY_MARKERS[:2])
        should_not += list(OILY_MARKERS[:1])
    elif oiliness == "high":
        should += list(OILY_MARKERS[:2])

    if acne == "high":
        # Dry skin with acne still needs anti-acne actives, but not a drying
        # BHA.  Gentler botanicals are asserted instead so the expectation does
        # not contradict the dryness rule above.
        gentle = [name for name in ACNE_MARKERS if name not in OILY_MARKERS]
        should += gentle[:2] if oiliness == "low" else list(ACNE_MARKERS[:2])

    if pigment == "high":
        should += list(PIGMENT_MARKERS[:2])

    should = [name for name in should if name not in should_not]

    return {
        "prefer_ingredients": sorted(set(should)),
        "avoid_ingredients": sorted(set(should_not)),
        "top3_distinct_products": True,
        "top3_distinct_brands": True,
        "price_tiers_distinct": True,
    }


def build_matrix() -> list[dict[str, Any]]:
    """All 27 cases with inputs and expected properties."""

    cases: list[dict[str, Any]] = []
    for oiliness, acne, pigment in product(("low", "mid", "high"), repeat=3):
        profile = build_profile(oiliness, acne, pigment)
        cases.append(
            {
                "case_id": profile.case_id(),
                "levels": {"oiliness": oiliness, "acne": acne, "pigment": pigment},
                "input": json.loads(profile.model_dump_json()),
                "expected_properties": _expectations(oiliness, acne, pigment),
                "human_review": "pending",
            }
        )
    return cases


def optional_axis_cases() -> list[dict[str, Any]]:
    """One-axis-at-a-time checks for ``wrinkle`` and ``pigment``.

    Scores are a weighted sum with no cross-axis terms, so an axis verified in
    isolation stays verified in combination.  A handful of joint cases guard the
    day that assumption stops holding.
    """

    cases: list[dict[str, Any]] = []
    markers = {
        "wrinkle": ("아데노신", "팔미토일펜타펩타이드-4"),
        "redness": REDNESS_MARKERS[:2],
    }
    for axis, prefer in markers.items():
        for level in ("low", "mid", "high"):
            profile = build_profile("mid", "mid", "mid").model_copy(
                update={axis: LEVEL_VALUES[level]}
            )
            cases.append(
                {
                    "case_id": f"AXIS_{axis}_{level}",
                    "levels": {axis: level, "others": "mid"},
                    "input": json.loads(profile.model_dump_json()),
                    "expected_properties": {
                        "prefer_ingredients": list(prefer) if level == "high" else [],
                        "avoid_ingredients": [],
                    },
                    "human_review": "pending",
                }
            )
    joint = build_profile("mid", "mid", "mid").model_copy(
        update={"wrinkle": LEVEL_VALUES["high"], "redness": LEVEL_VALUES["high"]}
    )
    cases.append(
        {
            "case_id": "AXIS_wrinkle_redness_both_high",
            "levels": {"wrinkle": "high", "redness": "high", "others": "mid"},
            "input": json.loads(joint.model_dump_json()),
            "expected_properties": {
                "prefer_ingredients": ["마데카소사이드"],
                "avoid_ingredients": [],
            },
            "human_review": "pending",
        }
    )
    return cases


def edge_cases() -> list[dict[str, Any]]:
    """Inputs that must be rejected or handled specially."""

    base = {
        "schema_version": "1.0",
        "model_version": FIXTURE_MODEL_VERSION,
        "captured_at": FIXTURE_CAPTURED_AT.isoformat(),
        "image_quality": 0.9,
        "oiliness": 0.5,
        "acne": 0.5,
        "pigment": 0.5,
    }
    return [
        {"case_id": "EDGE_out_of_range", "input": {**base, "oiliness": 1.5}, "expect": "reject"},
        {"case_id": "EDGE_negative", "input": {**base, "acne": -0.1}, "expect": "reject"},
        {"case_id": "EDGE_missing_axis", "input": {k: v for k, v in base.items() if k != "acne"}, "expect": "reject"},
        {"case_id": "EDGE_unknown_field", "input": {**base, "acne_scoree": 0.5}, "expect": "reject"},
        {"case_id": "EDGE_low_quality", "input": {**base, "image_quality": 0.4}, "expect": "retake"},
        {"case_id": "EDGE_optional_axes", "input": {**base, "pore": 0.7, "redness": 0.2}, "expect": "accept"},
    ]


def write_fixture(path: Path) -> dict[str, int]:
    """Write the matrix and edge cases to ``path`` and report their counts."""

    payload = {
        "contract_version": "skin-profile-fixture-v1",
        "generated_from": "cosmetic.recommender.fixtures",
        "level_values": LEVEL_VALUES,
        "cases": build_matrix(),
        "optional_axis_cases": optional_axis_cases(),
        "edge_cases": edge_cases(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "cases": len(payload["cases"]),
        "optional_axis_cases": len(payload["optional_axis_cases"]),
        "edge_cases": len(payload["edge_cases"]),
    }
