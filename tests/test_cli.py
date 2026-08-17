from __future__ import annotations

from typer.testing import CliRunner

from cosmetic.cli import app
from scripts import crawl_oliveyoung as crawl_wrapper


def test_oliveyoung_compatibility_wrapper_fixes_the_source(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_app(*, args: list[str], prog_name: str) -> None:
        captured["args"] = args
        captured["prog_name"] = prog_name

    monkeypatch.setattr(crawl_wrapper, "app", fake_app)
    crawl_wrapper.main(["--limit", "5", "--no-images"])

    assert captured == {
        "args": ["crawl", "oliveyoung", "--limit", "5", "--no-images"],
        "prog_name": "crawl-oliveyoung",
    }


def test_cli_rejects_non_approved_catalog_category_before_network() -> None:
    result = CliRunner().invoke(
        app,
        ["crawl", "oliveyoung", "--category", "makeup", "--allow-network"],
    )

    assert result.exit_code != 0
    assert "category=approved_skincare" in result.output


def test_cli_catalog_help_exposes_explicit_network_opt_in() -> None:
    result = CliRunner().invoke(app, ["crawl", "--help"])

    assert result.exit_code == 0
    assert "--allow-network" in result.output
    assert "approved_skincare" in result.output
    assert "--retry-review" in result.output
    assert "--expand-cumulati" in result.output
    assert "--retry-product-4" in result.output
    assert "--retry-ingredien" in result.output


def test_cli_cumulative_50_requires_explicit_network_opt_in() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "20",
            "--images",
            "--expand-cumulative-50",
        ],
    )

    assert result.exit_code != 0
    assert "requires" in result.output
    assert "--allow-network" in result.output


def test_cli_cumulative_50_forbids_browser_and_missing_images() -> None:
    browser = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "20",
            "--allow-network",
            "--allow-browser-fallback",
            "--expand-cumulative-50",
        ],
    )
    no_images = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "20",
            "--no-images",
            "--allow-network",
            "--expand-cumulative-50",
        ],
    )

    assert browser.exit_code != 0
    assert "forbids" in browser.output
    assert "--allow-browser-fallback" in browser.output
    assert no_images.exit_code != 0
    assert "requires --images" in no_images.output


def test_cli_cumulative_50_requires_configured_exact_scope() -> None:
    wrong_limit = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "49",
            "--reviews-per-product",
            "20",
            "--allow-network",
            "--expand-cumulative-50",
        ],
    )
    wrong_reviews = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "19",
            "--allow-network",
            "--expand-cumulative-50",
        ],
    )

    assert wrong_limit.exit_code != 0
    assert "configured" in wrong_limit.output
    assert "target product limit" in wrong_limit.output
    assert wrong_reviews.exit_code != 0
    assert "configured" in wrong_reviews.output
    assert "approved review limit" in wrong_reviews.output


def test_cli_h013_requires_expansion_and_browser_opt_ins() -> None:
    missing_expansion = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "20",
            "--images",
            "--allow-network",
            "--allow-browser-fallback",
            "--retry-product-403-browser",
        ],
    )
    missing_browser = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "50",
            "--reviews-per-product",
            "20",
            "--images",
            "--allow-network",
            "--expand-cumulative-50",
            "--retry-product-403-browser",
        ],
    )

    assert missing_expansion.exit_code != 0
    assert "requires --expand-cumulative-50" in missing_expansion.output
    assert missing_browser.exit_code != 0
    assert "requires --allow-browser-fallback" in missing_browser.output


def test_cli_ingredients_first_requires_exact_offline_stage_scope() -> None:
    missing_network = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "100", "--reviews-per-product", "0",
            "--no-images", "--ingredients-first",
        ],
    )
    browser = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "100", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first",
        ],
    )
    default_stages = CliRunner().invoke(
        app,
        ["crawl", "oliveyoung", "--limit", "100", "--allow-network", "--ingredients-first"],
    )

    assert missing_network.exit_code != 0
    assert browser.exit_code != 0
    assert default_stages.exit_code != 0


def test_cli_h014_requires_ingredients_network_browser_and_full_target() -> None:
    missing_mode = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--retry-ingredients-403-browser",
        ],
    )
    missing_network = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-browser-fallback", "--ingredients-first",
            "--retry-ingredients-403-browser",
        ],
    )
    missing_browser = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--ingredients-first",
            "--retry-ingredients-403-browser",
        ],
    )
    partial_target = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "150", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first", "--retry-ingredients-403-browser",
        ],
    )

    assert "requires" in missing_mode.output
    assert "--ingredients-first" in missing_mode.output
    assert "requires" in missing_network.output
    assert "--allow-network" in missing_network.output
    assert "requires" in missing_browser.output
    assert "--allow-browser-fallback" in missing_browser.output
    assert "configured full target" in partial_target.output


def test_cli_h015_requires_ingredients_network_browser_and_full_target() -> None:
    flag = "--retry-ingredients-article-403-browser"
    missing_mode = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback", flag,
        ],
    )
    missing_network = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-browser-fallback", "--ingredients-first", flag,
        ],
    )
    missing_browser = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--ingredients-first", flag,
        ],
    )
    partial_target = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "150", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first", flag,
        ],
    )
    h014_conflict = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1896", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first", "--retry-ingredients-403-browser", flag,
        ],
    )

    assert "requires --ingredients-first" in missing_mode.output
    assert "--allow-network" in missing_network.output
    assert "--allow-browser-fallback" in missing_browser.output
    assert "configured full target" in partial_target.output
    assert "mutually exclusive" in h014_conflict.output


def test_cli_h016_requires_ingredients_network_browser_and_exact_next_target() -> None:
    flag = "--retry-ingredients-next-detail-403-browser"
    common = [
        "crawl",
        "oliveyoung",
        "--limit",
        "1350",
        "--reviews-per-product",
        "0",
        "--no-images",
    ]
    missing_mode = CliRunner().invoke(
        app,
        [*common, "--allow-network", "--allow-browser-fallback", flag],
    )
    missing_network = CliRunner().invoke(
        app,
        [*common, "--allow-browser-fallback", "--ingredients-first", flag],
    )
    missing_browser = CliRunner().invoke(
        app,
        [*common, "--allow-network", "--ingredients-first", flag],
    )
    wrong_target = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1450", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first", flag,
        ],
    )
    h014_conflict = CliRunner().invoke(
        app,
        [
            *common,
            "--allow-network",
            "--allow-browser-fallback",
            "--ingredients-first",
            "--retry-ingredients-403-browser",
            flag,
        ],
    )

    assert "requires --ingredients-first" in missing_mode.output
    assert "--allow-network" in missing_network.output
    assert "--allow-browser-fallback" in missing_browser.output
    assert "H-016 retry requires" in wrong_target.output
    assert "mutually exclusive" in h014_conflict.output


def test_cli_h017_requires_ingredients_network_browser_and_exact_final_target() -> None:
    flag = "--retry-ingredients-final-article-403-browser"
    common = [
        "crawl",
        "oliveyoung",
        "--limit",
        "1896",
        "--reviews-per-product",
        "0",
        "--no-images",
    ]
    missing_mode = CliRunner().invoke(
        app,
        [*common, "--allow-network", "--allow-browser-fallback", flag],
    )
    missing_network = CliRunner().invoke(
        app,
        [*common, "--allow-browser-fallback", "--ingredients-first", flag],
    )
    missing_browser = CliRunner().invoke(
        app,
        [*common, "--allow-network", "--ingredients-first", flag],
    )
    wrong_target = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1850", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--allow-browser-fallback",
            "--ingredients-first", flag,
        ],
    )
    h015_conflict = CliRunner().invoke(
        app,
        [
            *common,
            "--allow-network",
            "--allow-browser-fallback",
            "--ingredients-first",
            "--retry-ingredients-article-403-browser",
            flag,
        ],
    )

    assert "requires --ingredients-first" in missing_mode.output
    assert "--allow-network" in missing_network.output
    assert "--allow-browser-fallback" in missing_browser.output
    assert "H-017 retry requires" in wrong_target.output
    assert "mutually exclusive" in h015_conflict.output


def test_cli_h018_requires_network_forbids_browser_and_requires_final_target() -> None:
    flag = "--retry-ingredients-final-article-403-no-browser"
    common = [
        "crawl",
        "oliveyoung",
        "--limit",
        "1896",
        "--reviews-per-product",
        "0",
        "--no-images",
    ]
    missing_mode = CliRunner().invoke(
        app,
        [*common, "--allow-network", flag],
    )
    missing_network = CliRunner().invoke(
        app,
        [*common, "--ingredients-first", flag],
    )
    browser_forbidden = CliRunner().invoke(
        app,
        [
            *common,
            "--allow-network",
            "--allow-browser-fallback",
            "--ingredients-first",
            flag,
        ],
    )
    wrong_target = CliRunner().invoke(
        app,
        [
            "crawl", "oliveyoung", "--limit", "1750", "--reviews-per-product", "0",
            "--no-images", "--allow-network", "--ingredients-first", flag,
        ],
    )
    h017_conflict = CliRunner().invoke(
        app,
        [
            *common,
            "--allow-network",
            "--allow-browser-fallback",
            "--ingredients-first",
            "--retry-ingredients-final-article-403-browser",
            flag,
        ],
    )

    assert "requires" in missing_mode.output
    assert "--ingredients-first" in missing_mode.output
    assert "--allow-network" in missing_network.output
    assert "forbids" in browser_forbidden.output
    assert "--allow-browser-fallback" in browser_forbidden.output
    assert "H-018 probe" in wrong_target.output
    assert "requires" in wrong_target.output
    assert "mutually exclusive" in h017_conflict.output


def test_cli_h019_requires_exact_mode_and_one_of_two_cumulative_targets() -> None:
    flag = "--skip-ingredients-blocked-article-continue-tail"
    base = [
        "crawl",
        "oliveyoung",
        "--reviews-per-product",
        "0",
        "--no-images",
    ]
    missing_mode = CliRunner().invoke(
        app,
        [*base, "--limit", "1850", "--allow-network", flag],
    )
    missing_network = CliRunner().invoke(
        app,
        [*base, "--limit", "1850", "--ingredients-first", flag],
    )
    browser_forbidden = CliRunner().invoke(
        app,
        [
            *base,
            "--limit",
            "1850",
            "--allow-network",
            "--allow-browser-fallback",
            "--ingredients-first",
            flag,
        ],
    )
    wrong_target = CliRunner().invoke(
        app,
        [
            *base,
            "--limit",
            "1800",
            "--allow-network",
            "--ingredients-first",
            flag,
        ],
    )
    h018_conflict = CliRunner().invoke(
        app,
        [
            *base,
            "--limit",
            "1896",
            "--allow-network",
            "--ingredients-first",
            "--retry-ingredients-final-article-403-no-browser",
            flag,
        ],
    )

    assert "requires" in missing_mode.output and "--ingredients-first" in missing_mode.output
    assert "requires" in missing_network.output and "--allow-network" in missing_network.output
    assert "forbids" in browser_forbidden.output
    assert "--allow-browser-fallback" in browser_forbidden.output
    assert "intermediate or final target" in wrong_target.output
    assert "mutually exclusive" in h018_conflict.output


def test_cli_review_406_probe_requires_explicit_network_opt_in() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "1",
            "--reviews-per-product",
            "10",
            "--retry-review-406-probe",
        ],
    )

    assert result.exit_code != 0
    assert "requires" in result.output
    assert "--allow-network" in result.output


def test_cli_review_406_probe_rejects_expanded_scope_before_network() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "2",
            "--reviews-per-product",
            "10",
            "--allow-network",
            "--retry-review-406-probe",
        ],
    )

    assert result.exit_code != 0
    assert "requires --limit 1" in result.output


def test_cli_review_406_batch_requires_explicit_network_opt_in() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "20",
            "--reviews-per-product",
            "20",
            "--retry-review-406-batch",
        ],
    )

    assert result.exit_code != 0
    assert "requires" in result.output
    assert "--allow-network" in result.output


def test_cli_review_406_batch_forbids_browser_fallback() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "20",
            "--reviews-per-product",
            "20",
            "--allow-network",
            "--allow-browser-fallback",
            "--retry-review-406-batch",
        ],
    )

    assert result.exit_code != 0
    assert "review 406 batch forbids" in result.output
    assert "--allow-browser-fallback" in result.output


def test_cli_review_406_batch_rejects_non_default_scope_before_network() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "19",
            "--reviews-per-product",
            "20",
            "--allow-network",
            "--retry-review-406-batch",
        ],
    )

    assert result.exit_code != 0
    assert "configured default product batch limit" in result.output


def test_cli_review_date_reparse_probe_forbids_network() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "1",
            "--reviews-per-product",
            "10",
            "--allow-network",
            "--reparse-review-date-probe",
        ],
    )

    assert result.exit_code != 0
    assert "reparse-review-date-probe forbids" in result.output
    assert "--allow-network" in result.output


def test_cli_review_date_reparse_probe_rejects_expanded_scope() -> None:
    result = CliRunner().invoke(
        app,
        [
            "crawl",
            "oliveyoung",
            "--limit",
            "2",
            "--reviews-per-product",
            "10",
            "--reparse-review-date-probe",
        ],
    )

    assert result.exit_code != 0
    assert "requires --limit 1" in result.output
