"""Offline checks for the initial policy gate."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmetic.common.paths import CONFIG_FILE, PROJECT_ROOT
from cosmetic.crawlers.oliveyoung.crawler import load_oliveyoung_config


def test_config_keeps_network_disabled_after_authorization_attestation() -> None:
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))

    assert config["crawling"]["enabled"] is False
    assert config["crawling"]["concurrency"] == 1
    assert config["crawling"]["compliance"]["authorization_confirmed"] is True
    assert (
        config["crawling"]["compliance"]["authorization_basis"]
        == "user_attestation_pending_evidence_archive"
    )
    assert config["sources"]["oliveyoung"]["enabled"] is False
    assert config["sources"]["hwahae"]["enabled"] is False


def test_oliveyoung_catalog_scope_matches_the_approved_contract() -> None:
    path = PROJECT_ROOT / "config" / "oliveyoung.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    scope = config["catalog_scope"]

    assert list(scope["categories"]) == [
        "skin_toner",
        "essence_serum_ampoule",
        "cream",
        "lotion",
    ]
    assert scope["product_scope"] == "current_displayed_unique_goods"
    assert scope["availability_policy"] == "exclude_temporarily_sold_out"
    assert scope["reviews_per_product"] == 20
    assert scope["review_sort_type"] == "DATETIME_DESC"
    assert scope["review_page_size"] == 10
    assert scope["image_policy"] == "representative_only_no_review_images"
    assert config["endpoints"]["review_cursor_current"]["body"] == {
        "goodsNumber": None,
        "page": 0,
        "reviewType": "ALL",
        "size": 10,
        "sortType": "DATETIME_DESC",
    }
    assert config["catalog_expansion"] == {
        "previous_limit": 20,
        "target_limit": 50,
        "max_consecutive_product_failures": 2,
        "max_verified_product_403_reopens": 2,
    }
    assert config["catalog_ingredients"] == {
        "completed_prefix": 50,
        "target_limit": 1896,
        "max_products_per_run": 100,
        "max_consecutive_product_failures": 2,
        "max_verified_product_403_reopens": 1,
        "max_verified_article_403_reopens": 1,
        "h016_detail_retry": {
            "previous_target_limit": 1250,
            "target_limit": 1350,
            "max_verified_product_403_reopens": 1,
        },
        "h017_article_retry": {
            "previous_target_limit": 1750,
            "target_limit": 1896,
            "max_verified_article_403_reopens": 1,
        },
        "h018_article_probe": {
            "previous_target_limit": 1750,
            "target_limit": 1896,
            "minimum_cooldown_seconds": 3600,
            "max_physical_requests": 1,
        },
        "h019_skip_tail": {
            "previous_target_limit": 1750,
            "intermediate_target_limit": 1850,
            "target_limit": 1896,
            "max_products_per_chunk": 100,
            "expected_tail_product_count": 146,
        },
        "scope_exclusion_rules": {
            "product_not_found_titles": ["상품을 찾을 수 없어요"],
            "sale_end_description_markers": ["판매종료 또는 중지"],
            "medical_device_group_titles": ["의료 기기"],
            "certification_labels": ["인증·허가"],
            "quasi_drug_value_markers": ["의약외품"],
            "material_composition_prefixes": ["성분 :", "성분:"],
        },
    }
    h016 = config["catalog_ingredients"]["h016_detail_retry"]
    assert h016["target_limit"] - h016["previous_target_limit"] == 100
    h017 = config["catalog_ingredients"]["h017_article_retry"]
    assert h017 == {
        "previous_target_limit": 1750,
        "target_limit": 1896,
        "max_verified_article_403_reopens": 1,
    }
    unresolved = 1 + h017["target_limit"] - h017["previous_target_limit"]
    assert unresolved == 147
    assert [
        min(config["catalog_ingredients"]["max_products_per_run"], unresolved - offset)
        for offset in range(
            0,
            unresolved,
            config["catalog_ingredients"]["max_products_per_run"],
        )
    ] == [100, 47]
    assert config["catalog_ingredients"]["h018_article_probe"] == {
        "previous_target_limit": 1750,
        "target_limit": 1896,
        "minimum_cooldown_seconds": 3600,
        "max_physical_requests": 1,
    }


def test_h019_config_requires_the_exact_100_plus_46_tail_split(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "config" / "oliveyoung.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["h019_skip_tail"][
        "intermediate_target_limit"
    ] = 1800
    path = tmp_path / "bad-h019.yaml"
    path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="exact bounded chunks"):
        load_oliveyoung_config(path)


def test_config_paths_are_relative_to_project() -> None:
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))

    for relative_path in config["paths"].values():
        path = Path(relative_path)
        assert not path.is_absolute()
        assert (PROJECT_ROOT / path).resolve().is_relative_to(PROJECT_ROOT)


def test_h018_config_rejects_cooldown_shorter_than_one_hour(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "config" / "oliveyoung.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["catalog_ingredients"]["h018_article_probe"][
        "minimum_cooldown_seconds"
    ] = 3599
    candidate = tmp_path / "oliveyoung-short-h018-cooldown.yaml"
    candidate.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="greater than or equal to 3600"):
        load_oliveyoung_config(candidate)
