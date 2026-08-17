"""Evidence provenance contract for externally researched ingredient labels."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cosmetic.preprocess.ingredient_labels import AxisScores, IngredientLabel, load_labels


def _external_label(**overrides: object) -> IngredientLabel:
    payload: dict[str, object] = {
        "contract_version": "ingredient-label-v2",
        "ingredient_key": "시험성분",
        "korean_name": "시험성분",
        "role": "active",
        "axes": AxisScores(aging=0.5),
        "confidence": 0.8,
        "evidence_source": "external_primary",
        "evidence_level": "clinical_ingredient",
        "evidence_urls": ("https://pubmed.ncbi.nlm.nih.gov/1/",),
        "evidence_summary": "무작위 대조 인체시험에서 주름 지표를 평가했다.",
        "review_status": "source_checked",
        "revision_id": "research-20260812-test-v1",
        "labeler": "codex-primary-source-review",
        "labeled_at": "2026-08-12T00:00:00+00:00",
    }
    payload.update(overrides)
    return IngredientLabel.model_validate(payload)


def test_v1_label_remains_backward_compatible() -> None:
    label = IngredientLabel(
        ingredient_key="기존성분",
        korean_name="기존성분",
        role="base",
        axes=AxisScores(),
        confidence=0.7,
        evidence_source="domain_prior",
    )

    assert label.contract_version == "ingredient-label-v1"
    assert label.evidence_level == "none"
    assert label.evidence_urls == ()
    assert label.review_status == "draft"
    assert label.revision_id == ""


def test_external_primary_label_records_reproducible_provenance() -> None:
    label = _external_label()

    assert label.contract_version == "ingredient-label-v2"
    assert label.review_status == "source_checked"
    assert label.evidence_urls == ("https://pubmed.ncbi.nlm.nih.gov/1/",)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidence_level", "none"),
        ("evidence_urls", ()),
        ("evidence_summary", ""),
        ("review_status", "draft"),
        ("revision_id", ""),
    ],
)
def test_external_primary_label_rejects_missing_provenance(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        _external_label(**{field: value})


def test_evidence_urls_require_https_and_are_unique() -> None:
    with pytest.raises(ValidationError):
        _external_label(evidence_urls=("http://example.com/paper",))
    with pytest.raises(ValidationError):
        _external_label(
            evidence_urls=(
                "https://pubmed.ncbi.nlm.nih.gov/1/",
                "https://pubmed.ncbi.nlm.nih.gov/1/",
            )
        )


def test_runtime_label_loading_is_strict_by_default(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    valid = _external_label()
    path.write_text(valid.model_dump_json() + "\n{not-json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"invalid label row .*:2"):
        load_labels(path)

    assert load_labels(path, strict=False) == {valid.ingredient_key: valid}
