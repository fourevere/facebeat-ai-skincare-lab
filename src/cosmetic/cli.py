"""Top-level Typer CLI; data commands are added only in their approved stage."""

from __future__ import annotations

import json
import typer

from cosmetic import __version__

app = typer.Typer(
    name="cosmetic",
    help="화장품 데이터·추천·RAG 파이프라인",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the package version."""

    typer.echo(__version__)


@app.command()
def crawl(
    source: str = typer.Argument(..., help="수집 소스(현재 oliveyoung만 지원)"),
    category: str = typer.Option(
        "approved_skincare",
        help="승인된 4개 스킨케어 하위 카테고리 묶음",
    ),
    limit: int = typer.Option(
        20,
        min=1,
        help="목록 전수 확인 후 누적으로 처리할 상품 수",
    ),
    reviews_per_product: int = typer.Option(
        20,
        min=0,
        help="상품당 보존할 리뷰 수(0이면 본문 수집 생략)",
    ),
    images: bool = typer.Option(True, "--images/--no-images", help="대표이미지 내부 캐시"),
    allow_network: bool = typer.Option(
        False,
        "--allow-network",
        help="실제 외부 요청을 명시적으로 허용",
    ),
    allow_browser_fallback: bool = typer.Option(
        False,
        "--allow-browser-fallback",
        help="랭킹/상품 HTML의 403에서 사용자 표시 브라우저 세션을 별도로 허용",
    ),
    retry_review_406_probe: bool = typer.Option(
        False,
        "--retry-review-406-probe",
        help="검증된 첫 406 상품 1건의 리뷰 API만 1회 재시도",
    ),
    retry_review_406_batch: bool = typer.Option(
        False,
        "--retry-review-406-batch",
        help="Retry only the approved review stages with verified first-attempt HTTP 406 evidence",
    ),
    reparse_review_date_probe: bool = typer.Option(
        False,
        "--reparse-review-date-probe",
        help="검증된 첫 상품의 저장된 리뷰 200 원본만 날짜 수정 파서로 재처리",
    ),
    expand_cumulative_50: bool = typer.Option(
        False,
        "--expand-cumulative-50",
        help="Process only the configured catalog slice 20:50 with fail-stop guards",
    ),
    retry_product_403_browser: bool = typer.Option(
        False,
        "--retry-product-403-browser",
        help="H-013: reopen two verified product-detail 403 states with one visible browser bootstrap",
    ),
    ingredients_first: bool = typer.Option(
        False,
        "--ingredients-first",
        help="Collect only product detail and official article after the completed prefix",
    ),
    retry_ingredients_403_browser: bool = typer.Option(
        False,
        "--retry-ingredients-403-browser",
        help=(
            "H-014: reopen the exact first verified ingredients detail 403 and use "
            "one visible product-page browser bootstrap"
        ),
    ),
    retry_ingredients_article_403_browser: bool = typer.Option(
        False,
        "--retry-ingredients-article-403-browser",
        help=(
            "H-015: reopen the exact first verified official-article 403 after "
            "one visible product-page cookie bootstrap"
        ),
    ),
    retry_ingredients_next_detail_403_browser: bool = typer.Option(
        False,
        "--retry-ingredients-next-detail-403-browser",
        help=(
            "H-016: consume one durable browser bootstrap for the first verified "
            "detail 403 in the configured next ingredient chunk"
        ),
    ),
    retry_ingredients_final_article_403_browser: bool = typer.Option(
        False,
        "--retry-ingredients-final-article-403-browser",
        help=(
            "H-017: recover one strictly verified final article 403 with a "
            "durable one-shot product-page bootstrap"
        ),
    ),
    retry_ingredients_final_article_403_no_browser: bool = typer.Option(
        False,
        "--retry-ingredients-final-article-403-no-browser",
        help=(
            "H-018: after the durable cooldown, issue one browserless POST for "
            "the exact consumed H-017 article and stop before the tail"
        ),
    ),
    skip_ingredients_blocked_article_continue_tail: bool = typer.Option(
        False,
        "--skip-ingredients-blocked-article-continue-tail",
        help=(
            "H-019: preserve one H-018-blocked article as an explicit user-approved "
            "skip and collect only the configured final tail, without a browser"
        ),
    ),
) -> None:
    """Run or resume one supervised local collection job."""

    if source.casefold() != "oliveyoung":
        raise typer.BadParameter("이번 단계에서는 source=oliveyoung만 지원합니다", param_hint="source")
    category_key = category.casefold()
    if category_key != "approved_skincare":
        raise typer.BadParameter(
            "이번 단계에서는 category=approved_skincare만 지원합니다",
            param_hint="category",
        )
    enabled_review_modes = sum(
        (
            retry_review_406_probe,
            retry_review_406_batch,
            reparse_review_date_probe,
            expand_cumulative_50,
            ingredients_first,
        )
    )
    if enabled_review_modes > 1:
        raise typer.BadParameter(
            "special catalog modes are mutually exclusive",
            param_hint="--retry-review-406-probe",
        )
    if retry_review_406_probe:
        if not allow_network:
            raise typer.BadParameter(
                "--retry-review-406-probe requires --allow-network",
                param_hint="--allow-network",
            )
        if allow_browser_fallback:
            raise typer.BadParameter(
                "review 406 probe forbids --allow-browser-fallback",
                param_hint="--allow-browser-fallback",
            )
        if limit != 1:
            raise typer.BadParameter(
                "review 406 probe requires --limit 1",
                param_hint="--limit",
            )
        if not 1 <= reviews_per_product <= 10:
            raise typer.BadParameter(
                "review 406 probe requires 1..10 reviews",
                param_hint="--reviews-per-product",
            )
    if retry_review_406_batch:
        if not allow_network:
            raise typer.BadParameter(
                "--retry-review-406-batch requires --allow-network",
                param_hint="--allow-network",
            )
        if allow_browser_fallback:
            raise typer.BadParameter(
                "review 406 batch forbids --allow-browser-fallback",
                param_hint="--allow-browser-fallback",
            )
    if reparse_review_date_probe:
        if allow_network:
            raise typer.BadParameter(
                "--reparse-review-date-probe forbids --allow-network",
                param_hint="--allow-network",
            )
        if allow_browser_fallback:
            raise typer.BadParameter(
                "review date reparse probe forbids --allow-browser-fallback",
                param_hint="--allow-browser-fallback",
            )
        if limit != 1:
            raise typer.BadParameter(
                "review date reparse probe requires --limit 1",
                param_hint="--limit",
            )
        if not 1 <= reviews_per_product <= 10:
            raise typer.BadParameter(
                "review date reparse probe requires 1..10 reviews",
                param_hint="--reviews-per-product",
            )
    if retry_product_403_browser and not expand_cumulative_50:
        raise typer.BadParameter(
            "--retry-product-403-browser requires --expand-cumulative-50",
            param_hint="--expand-cumulative-50",
        )
    if retry_product_403_browser and not allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-product-403-browser requires --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if retry_ingredients_403_browser and not ingredients_first:
        raise typer.BadParameter(
            "--retry-ingredients-403-browser requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if retry_ingredients_403_browser and not allow_network:
        raise typer.BadParameter(
            "--retry-ingredients-403-browser requires --allow-network",
            param_hint="--allow-network",
        )
    if retry_ingredients_403_browser and not allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-ingredients-403-browser requires --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if retry_ingredients_article_403_browser and not ingredients_first:
        raise typer.BadParameter(
            "--retry-ingredients-article-403-browser requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if retry_ingredients_article_403_browser and not allow_network:
        raise typer.BadParameter(
            "--retry-ingredients-article-403-browser requires --allow-network",
            param_hint="--allow-network",
        )
    if retry_ingredients_article_403_browser and not allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-ingredients-article-403-browser requires --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if retry_ingredients_next_detail_403_browser and not ingredients_first:
        raise typer.BadParameter(
            "--retry-ingredients-next-detail-403-browser requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if retry_ingredients_next_detail_403_browser and not allow_network:
        raise typer.BadParameter(
            "--retry-ingredients-next-detail-403-browser requires --allow-network",
            param_hint="--allow-network",
        )
    if retry_ingredients_next_detail_403_browser and not allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-ingredients-next-detail-403-browser requires --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if retry_ingredients_final_article_403_browser and not ingredients_first:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-browser requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if retry_ingredients_final_article_403_browser and not allow_network:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-browser requires --allow-network",
            param_hint="--allow-network",
        )
    if retry_ingredients_final_article_403_browser and not allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-browser requires --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if retry_ingredients_final_article_403_no_browser and any(
        (
            retry_ingredients_403_browser,
            retry_ingredients_article_403_browser,
            retry_ingredients_next_detail_403_browser,
            retry_ingredients_final_article_403_browser,
            skip_ingredients_blocked_article_continue_tail,
        )
    ):
        raise typer.BadParameter(
            "H-014 through H-019 ingredients modes are mutually exclusive",
            param_hint="--retry-ingredients-final-article-403-no-browser",
        )
    if retry_ingredients_final_article_403_no_browser and not ingredients_first:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-no-browser requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if retry_ingredients_final_article_403_no_browser and not allow_network:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-no-browser requires --allow-network",
            param_hint="--allow-network",
        )
    if retry_ingredients_final_article_403_no_browser and allow_browser_fallback:
        raise typer.BadParameter(
            "--retry-ingredients-final-article-403-no-browser forbids --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if skip_ingredients_blocked_article_continue_tail and not ingredients_first:
        raise typer.BadParameter(
            "--skip-ingredients-blocked-article-continue-tail requires --ingredients-first",
            param_hint="--ingredients-first",
        )
    if skip_ingredients_blocked_article_continue_tail and not allow_network:
        raise typer.BadParameter(
            "--skip-ingredients-blocked-article-continue-tail requires --allow-network",
            param_hint="--allow-network",
        )
    if skip_ingredients_blocked_article_continue_tail and allow_browser_fallback:
        raise typer.BadParameter(
            "--skip-ingredients-blocked-article-continue-tail forbids --allow-browser-fallback",
            param_hint="--allow-browser-fallback",
        )
    if sum(
        (
            retry_ingredients_403_browser,
            retry_ingredients_article_403_browser,
            retry_ingredients_next_detail_403_browser,
            retry_ingredients_final_article_403_browser,
            retry_ingredients_final_article_403_no_browser,
            skip_ingredients_blocked_article_continue_tail,
        )
    ) > 1:
        raise typer.BadParameter(
            "H-014 through H-019 ingredients modes are mutually exclusive",
            param_hint="--retry-ingredients-final-article-403-no-browser",
        )
    if ingredients_first:
        if not allow_network:
            raise typer.BadParameter(
                "--ingredients-first requires --allow-network",
                param_hint="--allow-network",
            )
        if allow_browser_fallback and not (
            retry_ingredients_403_browser
            or retry_ingredients_article_403_browser
            or retry_ingredients_next_detail_403_browser
            or retry_ingredients_final_article_403_browser
            or retry_ingredients_final_article_403_no_browser
            or skip_ingredients_blocked_article_continue_tail
        ):
            raise typer.BadParameter(
                "ingredients-first forbids --allow-browser-fallback",
                param_hint="--allow-browser-fallback",
            )
        if images:
            raise typer.BadParameter(
                "ingredients-first requires --no-images",
                param_hint="--no-images",
            )
        if reviews_per_product != 0:
            raise typer.BadParameter(
                "ingredients-first requires --reviews-per-product 0",
                param_hint="--reviews-per-product",
            )
    if expand_cumulative_50:
        if not allow_network:
            raise typer.BadParameter(
                "--expand-cumulative-50 requires --allow-network",
                param_hint="--allow-network",
            )
        if allow_browser_fallback and not retry_product_403_browser:
            raise typer.BadParameter(
                "cumulative-50 expansion forbids --allow-browser-fallback",
                param_hint="--allow-browser-fallback",
            )
        if not images:
            raise typer.BadParameter(
                "cumulative-50 expansion requires --images",
                param_hint="--images",
            )
    from cosmetic.common.paths import OLIVEYOUNG_CONFIG_FILE
    from cosmetic.crawlers.oliveyoung.catalog import OliveYoungCatalogCrawler
    from cosmetic.crawlers.oliveyoung.crawler import load_oliveyoung_config

    configured = (
        load_oliveyoung_config(OLIVEYOUNG_CONFIG_FILE)
        if expand_cumulative_50 or ingredients_first
        else None
    )
    if ingredients_first:
        assert configured is not None
        bounds = configured.catalog_ingredients
        if not bounds.completed_prefix < limit <= bounds.target_limit:
            raise typer.BadParameter(
                "ingredients-first limit must be above the completed prefix and at or below the approved target",
                param_hint="--limit",
            )
        if (
            retry_ingredients_403_browser or retry_ingredients_article_403_browser
        ) and limit != bounds.target_limit:
            raise typer.BadParameter(
                "ingredients 403 browser retry requires the configured full target",
                param_hint="--limit",
            )
        if (
            retry_ingredients_next_detail_403_browser
            and limit != bounds.h016_detail_retry.target_limit
        ):
            raise typer.BadParameter(
                "H-016 retry requires the configured next ingredient target",
                param_hint="--limit",
            )
        if (
            retry_ingredients_final_article_403_browser
            and limit != bounds.h017_article_retry.target_limit
        ):
            raise typer.BadParameter(
                "H-017 retry requires the configured final ingredient target",
                param_hint="--limit",
            )
        if (
            retry_ingredients_final_article_403_no_browser
            and limit != bounds.h018_article_probe.target_limit
        ):
            raise typer.BadParameter(
                "H-018 probe requires the configured final ingredient target",
                param_hint="--limit",
            )
        if skip_ingredients_blocked_article_continue_tail:
            if bounds.h019_skip_tail is None:
                raise typer.BadParameter(
                    "H-019 continuation is not configured",
                    param_hint="--skip-ingredients-blocked-article-continue-tail",
                )
            if limit not in {
                bounds.h019_skip_tail.intermediate_target_limit,
                bounds.h019_skip_tail.target_limit,
            }:
                raise typer.BadParameter(
                    "H-019 continuation requires the configured intermediate or final target",
                    param_hint="--limit",
                )
    if expand_cumulative_50:
        assert configured is not None
        if limit != configured.catalog_expansion.target_limit:
            raise typer.BadParameter(
                "cumulative-50 expansion requires the configured target product limit",
                param_hint="--limit",
            )
        if reviews_per_product != configured.catalog_scope.reviews_per_product:
            raise typer.BadParameter(
                "cumulative-50 expansion requires the configured approved review limit",
                param_hint="--reviews-per-product",
            )

    try:
        with OliveYoungCatalogCrawler(
            product_batch_limit=limit,
            review_limit=reviews_per_product,
            download_images=images,
            allow_network=allow_network,
            allow_browser_fallback=allow_browser_fallback,
            retry_review_406_probe=retry_review_406_probe,
            retry_review_406_batch=retry_review_406_batch,
            reparse_review_date_probe=reparse_review_date_probe,
            expand_cumulative_50=expand_cumulative_50,
            retry_product_403_browser=retry_product_403_browser,
            ingredients_first=ingredients_first,
            retry_ingredients_403_browser=retry_ingredients_403_browser,
            retry_ingredients_article_403_browser=(
                retry_ingredients_article_403_browser
            ),
            retry_ingredients_next_detail_403_browser=(
                retry_ingredients_next_detail_403_browser
            ),
            retry_ingredients_final_article_403_browser=(
                retry_ingredients_final_article_403_browser
            ),
            retry_ingredients_final_article_403_no_browser=(
                retry_ingredients_final_article_403_no_browser
            ),
            skip_ingredients_blocked_article_continue_tail=(
                skip_ingredients_blocked_article_continue_tail
            ),
            config_path=OLIVEYOUNG_CONFIG_FILE,
        ) as crawler:
            summary = crawler.run()
    except Exception as exc:
        typer.echo(f"수집 실패: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if not summary.batch_complete:
        typer.echo(
            f"수집 미완료: 선택 상품 {summary.products_incomplete}개의 필수 단계가 남았습니다.",
            err=True,
        )
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
