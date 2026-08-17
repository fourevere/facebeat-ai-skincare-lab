"""Real-snapshot regression for the post-Parquet G2.5 machine queue."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pytest

from cosmetic.preprocess.ingredient_review_queue import (
    IngredientReviewBuild,
    ReviewInputs,
    ReviewOutputs,
    build_ingredient_review_queue,
)
from cosmetic.preprocess.ingredient_labels import load_labels
from cosmetic.preprocess.ingredient_parquet_catalog import (
    build_parquet_products,
    load_handoff_rows,
)
from cosmetic.recommender.catalog import load_recommender_config
from cosmetic.recommender.rules import apply_filters, recommend
from cosmetic.recommender.schema import SkinProfile, UserPreferences
from cosmetic.recommender.survey import (
    avoid_group_ingredients,
    load_survey_config,
    safety_ingredients,
)
from scripts.build_ingredient_review_queue import write_review_outputs


@pytest.fixture(scope="module")
def review_build():
    return build_ingredient_review_queue()


@pytest.fixture(scope="module")
def runtime_catalog(review_build):
    root = Path(__file__).parents[1]
    inputs = review_build.policy.inputs
    rows = load_handoff_rows(
        root / inputs.products_parquet,
        root / inputs.products_manifest,
    )
    labels = load_labels(root / inputs.labels)
    config = load_recommender_config(root / inputs.recommender)
    products = build_parquet_products(
        rows, labels, review_build.identities, config
    )
    return products, config


def test_post_parquet_review_queue_snapshot(review_build) -> None:
    audit = review_build.audit

    assert audit.parquet_rows == 1439
    assert audit.token_occurrences == 57258
    assert audit.product_key_occurrences == 57233
    assert audit.observed_unique_keys == 2936
    assert audit.catalog_review_keys == 2790
    assert audit.resolved_canonical_keys == 2602
    assert audit.unresolved_observed_keys == 188
    assert audit.identity_status_counts == {
        "ambiguous": 5,
        "approved_synonym": 161,
        "exact_standard": 2587,
        "unmatched": 183,
    }
    assert audit.physical_label_rows == 575
    assert audit.effective_labels == 482
    assert audit.raw_configured_guard_keys == 37
    assert audit.canonical_guard_keys == 36
    assert audit.present_guard_keys == 32
    assert audit.nonzero_domain_prior_labels == 196
    assert audit.present_nonzero_domain_prior_labels == 195
    assert audit.absent_nonzero_domain_prior_labels == 1
    assert audit.review_phase_counts == {"D0": 91, "U0": 29, "D1": 51, "D2": 54}
    assert audit.review_queue_rows == 225
    assert audit.recommendation_cases == 34
    assert audit.recommendation_items == 306
    assert audit.domain_prior_reason_keys == 24
    assert audit.score_zero_order_impact_labels == 70
    assert audit.score_zero_membership_impact_labels == 64
    assert audit.score_zero_top1_impact_labels == 30
    assert audit.label_remove_order_impact_labels == 84
    assert audit.label_remove_membership_impact_labels == 72
    assert audit.label_remove_top1_impact_labels == 39
    assert not audit.human_decisions_complete
    assert not audit.freeze_complete


def test_queue_covers_every_prior_and_has_unique_keys(review_build) -> None:
    rows = review_build.audit.rows
    keys = [row.ingredient_key for row in rows]
    phases = Counter(row.review_phase for row in rows)

    assert len(keys) == len(set(keys)) == 225
    assert sum(phases[phase] for phase in ("D0", "D1", "D2")) == 196
    assert phases["U0"] == 29
    absent = [row for row in rows if not row.present_in_parquet]
    assert [(row.ingredient_key, row.review_phase) for row in absent] == [
        ("하이드로제네이티드폴리", "D1")
    ]


def test_identity_samples_are_explainable(review_build) -> None:
    identities = {row.observed_key: row for row in review_build.identities}

    assert identities["정제수"].status == "exact_standard"
    assert identities["폴리소르베이트20"].status == "approved_synonym"
    assert identities["폴리소르베이트20"].canonical_key == "폴리솔베이트20"
    assert identities["녹두추출물"].status == "ambiguous"
    assert identities["녹두추출물"].canonical_key is None
    assert identities["하이드로제네이티드폴리"].status == "unmatched"
    assert not identities["하이드로제네이티드폴리"].present_in_parquet


def _trusted_profile() -> SkinProfile:
    return SkinProfile(
        model_version="g25-hard-filter-test",
        captured_at="2026-01-01T00:00:00Z",
        image_quality=0.9,
        oiliness=0.5,
        acne=0.5,
        pigment=0.5,
        redness=None,
        wrinkle=None,
        pore=None,
    )


@pytest.mark.parametrize("group", ["fragrance", "alcohol", "essential_oil", "acid"])
def test_post_parquet_avoid_groups_reach_runtime_filter(runtime_catalog, group) -> None:
    products, config = runtime_catalog
    banned = avoid_group_ingredients([group])
    banned_ids = {
        product.product_id
        for product in products
        if product.ingredient_keys & banned
    }
    assert banned_ids, f"no post-Parquet product exercises avoid group {group}"

    prefs = UserPreferences(avoid_groups=(group,))
    survivors, _ = apply_filters(
        products, prefs, budget_ceiling=None, config=config
    )
    assert banned_ids.isdisjoint(product.product_id for product in survivors)

    result = recommend(_trusted_profile(), prefs, products, config)
    assert banned_ids.isdisjoint(item.product_id for item in result.items)


@pytest.mark.parametrize(
    "reason,prefs",
    [
        ("pregnant_or_nursing", UserPreferences(pregnant_or_nursing=True)),
        (
            "under_dermatological_care",
            UserPreferences(under_dermatological_care=True),
        ),
    ],
)
def test_post_parquet_safety_groups_reach_runtime_filter(
    runtime_catalog, reason, prefs
) -> None:
    products, config = runtime_catalog
    banned = safety_ingredients([reason])
    banned_ids = {
        product.product_id
        for product in products
        if product.ingredient_keys & banned
    }
    assert banned_ids, f"no post-Parquet product exercises safety reason {reason}"

    survivors, _ = apply_filters(
        products, prefs, budget_ceiling=None, config=config
    )
    assert banned_ids.isdisjoint(product.product_id for product in survivors)

    result = recommend(_trusted_profile(), prefs, products, config)
    assert banned_ids.isdisjoint(item.product_id for item in result.items)


def test_post_parquet_guard_inventory_matches_machine_audit(
    review_build, runtime_catalog
) -> None:
    products, _ = runtime_catalog
    survey = load_survey_config()
    configured = {
        ingredient
        for section in ("avoid_groups", "safety_exclusions")
        for entry in survey[section].values()
        for ingredient in entry["ingredients"]
    }
    present = {
        ingredient
        for product in products
        for ingredient in product.ingredient_keys
    }
    assert len(configured) == review_build.audit.raw_configured_guard_keys == 37
    assert len(configured & present) == review_build.audit.present_guard_keys == 32


def _clean_build(review_build, root: Path) -> IngredientReviewBuild:
    policy = review_build.policy.model_copy(
        update={
            "inputs": ReviewInputs(
                products_parquet="inputs/products.parquet",
                products_manifest="inputs/products.manifest.json",
                labels="inputs/labels.jsonl",
                mfds_dictionary="inputs/mfds.csv",
                survey="inputs/survey.yaml",
                recommender="inputs/recommender.yaml",
                ingredient="inputs/ingredient.yaml",
                fixtures="inputs/fixtures.json",
            ),
            "outputs": ReviewOutputs(
                audit_json="data/processed/audit.json",
                queue_csv="data/processed/queue.csv",
                identity_csv="data/processed/identity.csv",
                disposition_csv="data/external/dispositions.csv",
                machine_manifest="data/processed/manifest.json",
            ),
        }
    )
    return IngredientReviewBuild(
        audit=review_build.audit.model_copy(update={"producer_dirty": False}),
        identities=review_build.identities,
        policy=policy,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_writer_is_deterministic_and_preserves_human_decisions(
    review_build, tmp_path: Path
) -> None:
    build = _clean_build(review_build, tmp_path)
    paths = write_review_outputs(build, tmp_path)
    first_derived = {
        name: path.read_bytes()
        for name, path in paths.items()
        if name != "disposition_csv"
    }

    disposition = paths["disposition_csv"]
    blank_disposition_sha = _sha256(disposition)
    with disposition.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = tuple(rows[0])
    rows[0]["note"] = "사람이 남긴 판단은 재실행해도 보존"
    with disposition.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    paths = write_review_outputs(build, tmp_path)
    with disposition.open("r", encoding="utf-8", newline="") as handle:
        preserved = next(csv.DictReader(handle))
    assert preserved["note"] == "사람이 남긴 판단은 재실행해도 보존"
    assert paths["audit_json"].read_bytes() == first_derived["audit_json"]
    assert paths["queue_csv"].read_bytes() == first_derived["queue_csv"]
    assert paths["identity_csv"].read_bytes() == first_derived["identity_csv"]
    assert paths["machine_manifest"].read_bytes() == first_derived["machine_manifest"]

    manifest = json.loads(paths["machine_manifest"].read_text(encoding="utf-8"))
    assert manifest["output_sha256"]["audit_json"] == _sha256(paths["audit_json"])
    assert "disposition_template" not in manifest["output_sha256"]
    assert manifest["blank_disposition_template_sha256"] == blank_disposition_sha
    assert _sha256(disposition) != blank_disposition_sha


def test_writer_rejects_stale_disposition_before_replacing_outputs(
    review_build, tmp_path: Path
) -> None:
    build = _clean_build(review_build, tmp_path)
    paths = write_review_outputs(build, tmp_path)
    queue_before = paths["queue_csv"].read_bytes()
    disposition = paths["disposition_csv"]
    payload = disposition.read_text(encoding="utf-8")
    disposition.write_text(payload.replace(",D0,", ",D0," + "0" * 64, 1), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        write_review_outputs(build, tmp_path)
    assert paths["queue_csv"].read_bytes() == queue_before


def test_writer_rejects_dirty_source_and_output_outside_data(review_build, tmp_path: Path) -> None:
    dirty = IngredientReviewBuild(
        audit=review_build.audit.model_copy(update={"producer_dirty": True}),
        identities=review_build.identities,
        policy=review_build.policy,
    )
    with pytest.raises(ValueError, match="clean producer"):
        write_review_outputs(dirty, tmp_path)

    build = _clean_build(review_build, tmp_path)
    bad_policy = build.policy.model_copy(
        update={
            "outputs": build.policy.outputs.model_copy(
                update={"audit_json": "config/ingredient_review.yaml"}
            )
        }
    )
    with pytest.raises(ValueError, match="data/processed"):
        write_review_outputs(
            IngredientReviewBuild(
                audit=build.audit, identities=build.identities, policy=bad_policy
            ),
            tmp_path,
        )
