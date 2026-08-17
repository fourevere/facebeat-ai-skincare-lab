"""Idempotency and conflict tests for literature-backed label batches."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_label_research import apply_research_batch
from cosmetic.preprocess.ingredient_labels import AxisScores, IngredientLabel, load_labels


def _label(*, revision_id: str = "batch-a:ingredient:v1", aging: float = 0.4) -> IngredientLabel:
    return IngredientLabel(
        contract_version="ingredient-label-v2",
        ingredient_key="시험성분",
        korean_name="시험성분",
        role="active",
        axes=AxisScores(aging=aging),
        confidence=0.8,
        evidence_source="external_primary",
        evidence_level="clinical_ingredient",
        evidence_urls=("https://pubmed.ncbi.nlm.nih.gov/1/",),
        evidence_summary="대조 인체시험에서 주름 지표를 평가했다.",
        review_status="source_checked",
        revision_id=revision_id,
        labeler="test",
        labeled_at="2026-08-12T00:00:00+00:00",
    )


def _write(path: Path, labels: list[IngredientLabel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(label.model_dump_json() + "\n" for label in labels),
        encoding="utf-8",
    )


def test_batch_is_dry_run_safe_and_write_is_idempotent(tmp_path: Path) -> None:
    batch = tmp_path / "batch.jsonl"
    store = tmp_path / "labels.jsonl"
    _write(batch, [_label()])

    dry = apply_research_batch(batch, store, dry_run=True)
    assert dry.appended_rows == 1
    assert not store.exists()

    first = apply_research_batch(batch, store)
    second = apply_research_batch(batch, store)
    assert first.appended_rows == 1
    assert first.new_keys == 1
    assert second.appended_rows == 0
    assert second.skipped_existing_rows == 1
    assert len(store.read_text(encoding="utf-8").splitlines()) == 1


def test_existing_key_is_counted_as_revision(tmp_path: Path) -> None:
    batch = tmp_path / "batch.jsonl"
    store = tmp_path / "labels.jsonl"
    original = _label(revision_id="prior:v1", aging=0.1)
    revision = _label(revision_id="batch-a:ingredient:v2", aging=0.5)
    _write(store, [original])
    _write(batch, [revision])

    result = apply_research_batch(batch, store)

    assert result.revised_existing_keys == 1
    assert result.new_keys == 0


def test_reused_revision_id_with_changed_content_fails(tmp_path: Path) -> None:
    batch = tmp_path / "batch.jsonl"
    store = tmp_path / "labels.jsonl"
    _write(store, [_label(aging=0.2)])
    _write(batch, [_label(aging=0.7)])

    with pytest.raises(ValueError, match="revision_id content conflict"):
        apply_research_batch(batch, store)


def test_duplicate_revision_id_in_existing_store_fails(tmp_path: Path) -> None:
    batch = tmp_path / "batch.jsonl"
    store = tmp_path / "labels.jsonl"
    original = _label()
    duplicate = original.model_copy(
        update={"ingredient_key": "다른성분", "korean_name": "다른성분"}
    )
    _write(store, [original, duplicate])
    _write(batch, [_label(revision_id="next:v1")])

    with pytest.raises(ValueError, match="duplicate revision_id in existing label store"):
        apply_research_batch(batch, store)


def test_duplicate_key_in_one_batch_fails(tmp_path: Path) -> None:
    batch = tmp_path / "batch.jsonl"
    store = tmp_path / "labels.jsonl"
    _write(
        batch,
        [
            _label(revision_id="batch-a:ingredient:v1"),
            _label(revision_id="batch-a:ingredient:v2"),
        ],
    )

    with pytest.raises(ValueError, match="duplicate ingredient_key"):
        apply_research_batch(batch, store)


def test_reviewed_batches_are_applied_with_scoped_effective_axes() -> None:
    """Pin the reviewed scores and keep evidence-only exclusions out of scoring."""

    labels = load_labels(
        PROJECT_ROOT / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl"
    )
    expected = {
        "하이드록시피나콜론레티노에이트": ("aging", 0.2),
        "멘톨": ("sensitivity", -0.2),
        "유제놀": ("sensitivity", -0.4),
        "스피어민트잎오일": ("sensitivity", -0.3),
        "페퍼민트오일": ("sensitivity", -0.3),
        "코직애씨드": ("pigment", 0.4),
    }
    for ingredient_key, (axis, score) in expected.items():
        label = labels[ingredient_key]
        assert label.evidence_source == "external_primary"
        assert label.review_status == "source_checked"
        assert getattr(label.axes, axis) == score
        assert sum(value != 0.0 for value in label.axes.model_dump().values()) == 1

    # These keys are preference-only until exact efficacy evidence supports a
    # score.  Adding a zero-score row would still dilute the current sqrt-based
    # normalization denominator.
    assert {
        "베타인살리실레이트",
        "락토바이오닉애씨드",
        "필리핀오렌지껍질오일",
        "자몽껍질오일",
        "4-터피네올",
    }.isdisjoint(labels)


@pytest.mark.parametrize(
    ("filename", "rows", "sha256"),
    [
        (
            "ingredient_label_research_20260812.jsonl",
            29,
            "008f88abbc361f45648adeef46af150b709c2fe417a0237a093b9d3b36c7798e",
        ),
        (
            "ingredient_label_research_20260812_batch2.jsonl",
            6,
            "694be1194490575a44e9385a8c673ab4be4d0ef13046d8e711eac64d796111fa",
        ),
        (
            "ingredient_label_research_20260812_batch2_corrections.jsonl",
            2,
            "1dc57b1e0bf72187b891b8145485b83032b9f80f564f257d7c159431d70cfb73",
        ),
    ],
)
def test_canonical_research_batches_are_fully_applied_and_idempotent(
    filename: str, rows: int, sha256: str
) -> None:
    result = apply_research_batch(
        PROJECT_ROOT / "data" / "external" / filename,
        PROJECT_ROOT
        / "data"
        / "interim"
        / "ingredient_knowledge"
        / "axis_labels.jsonl",
        dry_run=True,
    )

    assert result.batch_sha256 == sha256
    assert result.batch_rows == rows
    assert result.appended_rows == 0
    assert result.skipped_existing_rows == rows
