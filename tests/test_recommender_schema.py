"""Offline tests for the recommender input contracts and the 27-case matrix."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from cosmetic.recommender.catalog import load_recommender_config
from cosmetic.recommender.fixtures import (
    build_matrix,
    build_profile,
    edge_cases,
    optional_axis_cases,
    write_fixture,
)
from cosmetic.recommender.schema import (
    MIN_TRUSTED_IMAGE_QUALITY,
    SkinProfile,
    UserPreferences,
    bucket,
)

BASE = {
    "model_version": "test-1.0",
    "captured_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    "image_quality": 0.9,
    "oiliness": 0.5,
    "acne": 0.5,
    "pigment": 0.5,
}


def test_accepts_a_well_formed_profile() -> None:
    profile = SkinProfile(**BASE)
    assert profile.schema_version == "1.0"
    assert profile.pore is None and profile.redness is None


@pytest.mark.parametrize("field,value", [("oiliness", 1.5), ("acne", -0.1), ("image_quality", 2.0)])
def test_rejects_out_of_range_axes(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        SkinProfile(**{**BASE, field: value})


def test_rejects_missing_required_axis() -> None:
    payload = {k: v for k, v in BASE.items() if k != "acne"}
    with pytest.raises(ValidationError):
        SkinProfile(**payload)


def test_rejects_unknown_field() -> None:
    """A typo must fail loudly rather than be silently ignored."""

    with pytest.raises(ValidationError):
        SkinProfile(**{**BASE, "acne_scoree": 0.5})


def test_profile_is_immutable() -> None:
    profile = SkinProfile(**BASE)
    with pytest.raises(ValidationError):
        profile.oiliness = 0.1  # type: ignore[misc]


def test_low_image_quality_is_not_trusted() -> None:
    assert SkinProfile(**{**BASE, "image_quality": 0.9}).is_trusted
    assert not SkinProfile(
        **{**BASE, "image_quality": MIN_TRUSTED_IMAGE_QUALITY - 0.01}
    ).is_trusted


@pytest.mark.parametrize(
    "value,expected", [(0.0, "low"), (0.33, "low"), (0.34, "mid"), (0.66, "mid"), (0.67, "high"), (1.0, "high")]
)
def test_bucket_boundaries(value: float, expected: str) -> None:
    assert bucket(value) == expected


def test_oiliness_weight_is_signed() -> None:
    """A dry reading must penalise oily-skin ingredients, not merely ignore them."""

    dry = SkinProfile(**{**BASE, "oiliness": 0.1}).rule_weights()
    oily = SkinProfile(**{**BASE, "oiliness": 0.9}).rule_weights()
    assert dry["oiliness"] < 0 < oily["oiliness"]


def test_unmeasured_axes_get_zero_weight() -> None:
    """A missing axis means 'unknown', so it must not contribute to the score."""

    weights = SkinProfile(**BASE).rule_weights()
    assert weights["pore"] == 0.0
    assert weights["redness"] == 0.0


def test_optional_axes_are_accepted_when_present() -> None:
    profile = SkinProfile(**{**BASE, "pore": 0.7, "redness": 0.2})
    weights = profile.rule_weights()
    assert weights["pore"] == pytest.approx(0.7)
    assert profile.level("pore") == "high"


def test_case_id_encodes_the_bucket_triple() -> None:
    assert build_profile("high", "high", "low").case_id() == "O3_A3_P1"
    assert build_profile("low", "mid", "low").case_id() == "O1_A2_P1"


def test_matrix_covers_every_combination() -> None:
    cases = build_matrix()
    assert len(cases) == 27
    assert len({c["case_id"] for c in cases}) == 27


def test_matrix_expectations_are_directionally_consistent() -> None:
    """Dry cases must never be told to prefer a BHA."""

    for case in build_matrix():
        prefer = case["expected_properties"]["prefer_ingredients"]
        if case["levels"]["oiliness"] == "low":
            assert "살리실릭애씨드" not in prefer


def test_edge_cases_behave_as_declared() -> None:
    for case in edge_cases():
        payload = dict(case["input"])
        if case["expect"] == "reject":
            with pytest.raises(ValidationError):
                SkinProfile(**payload)
        else:
            profile = SkinProfile(**payload)
            assert profile.is_trusted is (case["expect"] != "retake")


def test_measured_wrinkle_overrides_the_age_prior() -> None:
    """A direct reading must beat an estimate, and absence must fall back."""

    measured = SkinProfile(**{**BASE, "wrinkle": 0.8}).rule_weights(age_prior=0.3)
    assert measured["aging"] == pytest.approx(0.8)

    unmeasured = SkinProfile(**BASE).rule_weights(age_prior=0.3)
    assert unmeasured["aging"] == pytest.approx(0.3)


def test_unmeasured_axes_all_default_to_zero_weight() -> None:
    """An unmeasured axis carries no weight — including ``aging``.

    ``redness`` and ``pore`` have always behaved this way, but ``aging`` shipped
    with a 0.3 prior that ranked anti-ageing actives for people whose wrinkles
    were never measured (docs/16 3.1).  Nothing raises when a prior drifts back
    up; only this assertion catches it.
    """

    weights = SkinProfile(**BASE).rule_weights()
    for axis in ("redness", "pore", "aging"):
        assert weights[axis] == pytest.approx(0.0), axis


def test_shipped_config_scores_no_unmeasured_axis() -> None:
    """The default in code and the value in config must not disagree."""

    assert float(load_recommender_config()["default_age_prior"]) == pytest.approx(0.0)


def test_optional_axis_cases_vary_one_axis_at_a_time() -> None:
    cases = optional_axis_cases()
    assert len(cases) == 7  # 3 wrinkle + 3 pigment + 1 joint
    for case in cases:
        profile = SkinProfile(**case["input"])
        assert profile.oiliness == pytest.approx(0.5)
        assert profile.acne == pytest.approx(0.5)
        assert profile.pigment == pytest.approx(0.5)


def test_fixture_file_round_trips(tmp_path) -> None:
    counts = write_fixture(tmp_path / "skin_profile_27cases.json")
    assert counts == {"cases": 27, "optional_axis_cases": 7, "edge_cases": 6}
    payload = json.loads((tmp_path / "skin_profile_27cases.json").read_text(encoding="utf-8"))
    for case in payload["cases"] + payload["optional_axis_cases"]:
        SkinProfile(**case["input"])


def test_preferences_reject_inverted_budget() -> None:
    with pytest.raises(ValidationError):
        UserPreferences(budget_min=50000, budget_max=10000)


def test_sensitivity_axis_is_off_unless_declared() -> None:
    """Imaging cannot supply this axis, so it stays at zero until the survey does."""

    assert UserPreferences().sensitivity_weight() == 0.0
    assert UserPreferences(sensitivity=1.0).sensitivity_weight() == 1.0
