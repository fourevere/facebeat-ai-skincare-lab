"""Current-snapshot regression for ingredient research priority."""

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_priority_audit import audit_ingredient_priorities


def test_current_priority_snapshot_is_reproducible() -> None:
    report = audit_ingredient_priorities(PROJECT_ROOT)

    assert report.total_articles == 1_894
    assert report.parse_complete_products == 1_698
    assert report.physical_label_rows == 575
    assert report.effective_labels == 482
    assert report.catalog_unique_ingredients == 2_995
    assert report.present_labeled_ingredients == 481
    assert report.unlabeled_ingredients == 2_514
    assert report.effective_nonzero_labels == 390
    assert report.present_nonzero_labels == 389
    assert report.configured_guard_keys == 37
    assert report.present_guard_keys == 32
    assert report.runtime_critical_ingredients == 395
    assert report.priority_unlabeled_candidates == 61
    assert report.priority_unlabeled_additional == 60
    assert report.provisional_meaningful_ingredients == 455
    assert report.nonzero_domain_prior_labels == 196
    assert report.present_nonzero_domain_prior_labels == 195
    assert report.domain_prior_reason_ingredients == 21
    assert report.domain_prior_positive_reason_ingredients == 20
    assert report.domain_prior_negative_reason_ingredients == 5
    assert report.domain_review_d0 == 21
    assert report.domain_review_d1 == 75
    assert report.domain_review_d2 == 100
    assert report.unlabeled_review_u0 == 60
    assert report.review_queue_rows == 256
    assert report.recommendation_cases == 34
    assert report.recommendation_items == 306

    queue = [row for row in report.rows if row.review_phase != "none"]
    assert len(queue) == report.review_queue_rows
    assert len({row.ingredient_key for row in queue}) == report.review_queue_rows
