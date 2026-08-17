"""Integration checks for the deterministic tokenization audit."""

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_token_audit import audit_ingredient_tokenization


def test_saved_catalog_has_no_silent_zero_parse_or_guard_miss() -> None:
    report = audit_ingredient_tokenization(PROJECT_ROOT)

    assert report.total_articles == 1_894
    assert report.raw_missing_products == 9
    assert report.nonempty_zero_token_products == 0
    assert report.hard_filter_integrity_passed
    assert report.preference_guard_misses == ()
    assert report.safety_guard_misses == ()
    assert (
        report.parse_complete_products + report.parse_incomplete_products
        == report.total_articles
    )
    assert len(report.issues) == report.parse_incomplete_products
    assert report.input_sha256["labels"] == (
        "af67d5f1bcab5d629c44607e45a43202bcf5811b28a5154700ddab96fd261db5"
    )
