"""Offline tests for the survey contract and its ingredient expansion."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cosmetic.recommender.schema import SkinProfile, UserPreferences
from cosmetic.recommender.survey import (
    avoid_group_ingredients,
    excluded_ingredients,
    load_survey_config,
    questions,
    relaxation_policy,
    safety_ingredients,
)
from tests.test_recommender_schema import BASE


def test_defaults_exclude_nothing() -> None:
    prefs = UserPreferences()
    assert excluded_ingredients(prefs) == {"preference": frozenset(), "safety": frozenset()}
    assert prefs.sensitivity_weight() == 0.0


def test_sensitivity_is_three_level_not_boolean() -> None:
    """A reported frequency carries more signal than a yes/no self-diagnosis."""

    assert UserPreferences(sensitivity=0.5).sensitivity_weight() == 0.5
    with pytest.raises(ValidationError):
        UserPreferences(sensitivity=1.5)


def test_avoid_groups_expand_to_ingredient_keys() -> None:
    keys = avoid_group_ingredients(["fragrance"])
    assert "향료" in keys and "리모넨" in keys
    assert {"유제놀", "멘톨", "스피어민트잎오일", "페퍼민트오일"} <= keys
    assert "살리실릭애씨드" not in keys

    assert {"베타인살리실레이트", "락토바이오닉애씨드"} <= (
        avoid_group_ingredients(["acid"])
    )
    assert {
        "스피어민트잎오일",
        "필리핀오렌지껍질오일",
        "자몽껍질오일",
        "페퍼민트오일",
    } <= avoid_group_ingredients(["essential_oil"])


def test_unknown_group_is_rejected() -> None:
    with pytest.raises(KeyError):
        avoid_group_ingredients(["nonexistent"])


def test_safety_and_preference_exclusions_stay_separate() -> None:
    """Relaxation must not be able to drop a safety exclusion by accident."""

    prefs = UserPreferences(avoid_groups=("fragrance",), pregnant_or_nursing=True)
    result = excluded_ingredients(prefs)
    assert "향료" in result["preference"]
    assert "레티놀" in result["safety"]
    assert "레티놀" not in result["preference"]


def test_dermatological_care_excludes_acids() -> None:
    keys = safety_ingredients(["under_dermatological_care"])
    assert "살리실릭애씨드" in keys


def test_safety_reasons_reflect_answers() -> None:
    assert UserPreferences().safety_reasons() == ()
    prefs = UserPreferences(pregnant_or_nursing=True, under_dermatological_care=True)
    assert set(prefs.safety_reasons()) == {"pregnant_or_nursing", "under_dermatological_care"}


def test_safety_is_never_relaxable() -> None:
    policy = relaxation_policy()
    assert "safety" in policy["never_relax"]
    assert "avoid_groups" in policy["never_relax"]
    assert "budget_max" in policy["relaxable"]


def test_survey_never_asks_what_the_model_measures() -> None:
    """Duplicating a measured axis would create a conflict with no resolution."""

    measured = {"oiliness", "redness", "acne", "wrinkle", "pigment", "pore"}
    assert {q["key"] for q in questions()}.isdisjoint(measured)


def test_every_question_declares_requiredness_and_choices() -> None:
    for question in questions():
        assert question["text"]
        assert isinstance(question["required"], bool)
        assert question["choices"], question["key"]


def test_budget_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        UserPreferences(budget_min=50000, budget_max=10000)


def test_survey_supplies_the_axis_the_image_cannot() -> None:
    """The one place the two inputs merge."""

    weights = SkinProfile(**BASE).rule_weights()
    assert weights["sensitivity"] == 0.0

    weights["sensitivity"] = UserPreferences(sensitivity=1.0).sensitivity_weight()
    assert weights["sensitivity"] == 1.0


def test_safety_exclusions_use_real_catalog_spellings() -> None:
    """A misspelt exclusion fails open — the filter silently lets the product through.

    ``레티날`` was listed instead of the catalogue's ``레틴알``, so 37 retinal
    products stayed visible to pregnant users.  At least one spelling per safety
    ingredient family must exist in the catalogue for the filter to do anything.
    """

    from cosmetic.recommender.catalog import build_catalog

    catalog = build_catalog()
    present: set[str] = set()
    for product in catalog:
        present |= product.ingredient_keys

    config = load_survey_config()
    for reason, entry in config["safety_exclusions"].items():
        listed = set(entry["ingredients"])
        assert listed & present, f"no listed ingredient for {reason} exists in the catalogue"


def test_config_groups_match_the_literal_type() -> None:
    config = load_survey_config()
    for question in config["questions"]:
        if question["key"] == "avoid_groups":
            declared = {c["value"] for c in question["choices"]}
            assert declared == set(config["avoid_groups"])
