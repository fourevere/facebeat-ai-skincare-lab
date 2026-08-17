"""Offline tests for ingredient-list tokenization.

Olive Young ships the same field in at least five separator conventions.  The
comma form was the only one parsed, so products using ``@``, literal ``[]`` or
plain spaces lost every ingredient — including the ones the safety filter is
built on.  A user who declared a fragrance allergy was shown fragranced
products because ``향료`` never became a token.

These tests fix the two halves of that: every format must yield exact tokens,
and no format may invent one.  Splitting a space-separated list without knowing
the names is guesswork, so unmatched text is reported rather than guessed.
"""

from __future__ import annotations

import json
import re

import pytest
import yaml

from cosmetic.common.paths import PROJECT_ROOT
from cosmetic.preprocess.ingredient_knowledge import (
    IngredientVocabulary,
    _read_catalog_frequency,
    build_vocabulary,
    load_config,
    normalize_identity,
    normalize_name,
    tokenize_ingredients,
    tokenize_ingredients_detailed,
)
from cosmetic.recommender.catalog import default_vocabulary

SNAPSHOT_AXIS_LABELS_SHA256 = (
    "af67d5f1bcab5d629c44607e45a43202bcf5811b28a5154700ddab96fd261db5"
)

SETTINGS = load_config(PROJECT_ROOT / "config" / "ingredient_knowledge.yaml").get(
    "normalization", {}
)


@pytest.fixture(scope="module")
def vocab() -> IngredientVocabulary:
    return default_vocabulary(PROJECT_ROOT, SETTINGS)


@pytest.fixture(scope="module")
def articles() -> dict[str, str]:
    path = PROJECT_ROOT / "data" / "interim" / "oliveyoung_catalog" / "product_articles.jsonl"
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["source_product_id"]] = row.get("ingredients_raw") or ""
    return out


def keys(result) -> set[str]:
    return {normalize_name(token) for token in result.tokens}


def parse(text: str, vocabulary: IngredientVocabulary | None = None):
    return tokenize_ingredients_detailed(text, SETTINGS, vocabulary)


# ---------------------------------------------------------------------------
# existing formats must not regress
# ---------------------------------------------------------------------------


def test_comma_format_is_unchanged() -> None:
    result = parse("정제수, 글리세린, 향료")
    assert result.tokens == ("정제수", "글리세린", "향료")
    assert result.detected_format == "comma"
    assert result.parse_complete


def test_missing_ingredient_text_is_explicitly_incomplete() -> None:
    result = parse("")
    assert result.tokens == ()
    assert not result.parse_complete
    assert result.warnings == ("ingredients_missing",)


def test_newline_and_middot_formats() -> None:
    assert parse("정제수\n글리세린\n향료\n판테놀").tokens == (
        "정제수",
        "글리세린",
        "향료",
        "판테놀",
    )
    assert parse("정제수·글리세린·향료·판테놀").tokens == (
        "정제수",
        "글리세린",
        "향료",
        "판테놀",
    )


def test_legacy_helper_keeps_its_signature() -> None:
    """``tokenize_ingredients(text, settings)`` is still a list of strings."""

    tokens = tokenize_ingredients("정제수, 글리세린, 향료", SETTINGS)
    assert tokens == ["정제수", "글리세린", "향료"]
    assert isinstance(tokens, list)


def test_duplicates_are_preserved() -> None:
    """``catalog.py`` divides by the token count, so collapsing repeats rescores."""

    assert parse("정제수, 향료, 향료").tokens == ("정제수", "향료", "향료")


# ---------------------------------------------------------------------------
# new formats
# ---------------------------------------------------------------------------


def test_at_separated_format() -> None:
    result = parse("정제수@글리세린@레틴알@향료")
    assert result.tokens == ("정제수", "글리세린", "레틴알", "향료")
    assert result.detected_format == "at"


def test_empty_bracket_separated_format() -> None:
    result = parse("정제수 [] 글리세린 [] 레티닐팔미테이트 [] 향료")
    assert result.tokens == ("정제수", "글리세린", "레티닐팔미테이트", "향료")
    assert result.detected_format == "empty_bracket"


def test_a_single_at_is_not_a_delimiter() -> None:
    """One occurrence is likelier to be part of a name than a separator."""

    assert "at" not in parse("정제수, 글리세린@이상한것, 향료").detected_format


def test_space_only_format_needs_a_vocabulary(vocab) -> None:
    text = "정제수 변성알코올 살리실릭애씨드 락틱애씨드"

    # Without names to match against, the run stays whole — the historical
    # behaviour.  Anything longer than 40 characters is then dropped outright,
    # which is how 69 products ended up with no ingredients at all.
    without = parse(text, None)
    assert without.tokens == ("정제수변성알코올살리실릭애씨드락틱애씨드",)
    assert normalize_name("살리실릭애씨드") not in keys(without)

    with_vocab = parse(text, vocab)
    assert with_vocab.detected_format == "space"
    assert keys(with_vocab) == {"정제수", "변성알코올", "살리실릭애씨드", "락틱애씨드"}


def test_mixed_formats_in_one_field(vocab) -> None:
    text = "[토너]\n정제수, 글리세린\n[크림] 정제수@향료@리모넨"
    result = parse(text, vocab)
    assert {"정제수", "글리세린", "향료", "리모넨"} <= keys(result)
    assert "[토너]" not in result.tokens
    assert "[크림]" not in result.tokens


# ---------------------------------------------------------------------------
# names that must survive intact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("정제수, 1,2-헥산다이올, 글리세린", "1,2-헥산다이올"),
        ("정제수, 2-올레아미도-1,3-옥타데칸디올, 글리세린", "2-올레아미도-1,3-옥타데칸디올"),
    ],
)
def test_a_comma_between_digits_belongs_to_the_name(text, expected) -> None:
    assert expected in parse(text).tokens


@pytest.mark.parametrize(
    "left",
    ["메틸글루세스-20", "폴리글리세린-3", "폴리쿼터늄-51"],
)
def test_a_digit_ending_ingredient_is_split_from_numeric_prefix_name(
    left, vocab
) -> None:
    result = parse(f"정제수, {left},1,2-헥산다이올, 글리세린", vocab)
    assert left in result.tokens
    assert "1,2-헥산다이올" in result.tokens
    assert f"{left},1,2-헥산다이올" not in result.tokens
    assert any(
        warning.startswith("numeric_ingredient_boundary_split:")
        for warning in result.warnings
    )


def test_unknown_numeric_boundary_is_not_guessed(vocab) -> None:
    result = parse("정제수, 알수없는20,1,2-헥산다이올, 글리세린", vocab)
    assert "알수없는20" not in result.tokens
    assert not any(
        warning.startswith("numeric_ingredient_boundary_split:")
        for warning in result.warnings
    )


def test_authoritative_whole_name_wins_over_possible_numeric_split(vocab) -> None:
    whole = "메틸글루세스-20,1,2-헥산다이올"
    vocabulary = IngredientVocabulary(
        keys=vocab.keys | {normalize_identity(whole)},
        max_words=vocab.max_words,
        guarded_keys=vocab.guarded_keys,
    )
    result = parse(f"정제수, {whole}, 글리세린", vocabulary)
    assert whole in result.tokens
    assert not any(
        warning.startswith("numeric_ingredient_boundary_split:")
        for warning in result.warnings
    )


def test_slash_and_hyphen_are_not_separators() -> None:
    result = parse("카프릴릭/카프릭트라이글리세라이드, C12-15알킬벤조에이트, 폴리쿼터늄-51")
    assert result.tokens == (
        "카프릴릭/카프릭트라이글리세라이드",
        "C12-15알킬벤조에이트",
        "폴리쿼터늄-51",
    )


def test_a_standard_name_containing_a_space_stays_one_token() -> None:
    """``청색 1호`` is one ingredient; splitting on the space invents two."""

    vocabulary = IngredientVocabulary(
        keys=frozenset({"청색1호", "정제수", "향료"}), max_words=4
    )
    result = parse("정제수 청색 1호 향료", vocabulary)
    assert keys(result) == {"정제수", "청색1호", "향료"}


def test_annotation_parentheses_are_stripped_but_standard_name_parentheses_survive(vocab) -> None:
    result = parse(
        "정제수, 나이아신아마이드(비타민B3), 적색104호의(1), 향료", vocab
    )
    assert result.tokens == (
        "정제수",
        "나이아신아마이드",
        "적색104호의(1)",
        "향료",
    )


def test_trailing_bracket_annotation_is_removed_only_from_a_known_base(vocab) -> None:
    result = parse("판테놀[Vitamin B 2.51%], 황색4호[ILN47580], 향료", vocab)
    assert {"판테놀", "황색4호", "향료"} <= set(result.tokens)


def test_edge_footnote_markers_do_not_hide_ingredients(vocab) -> None:
    result = parse("정제수*, *레티놀, 향료**, 오렌지껍질오일++", vocab)
    assert {"정제수", "레티놀", "향료", "오렌지껍질오일"} <= set(result.tokens)
    assert "edge_annotation_stripped" in result.warnings


def test_zero_width_format_character_does_not_change_the_ingredient_key(vocab) -> None:
    result = parse("정제수, 시트로넬올\u200b, 향료", vocab)
    assert "시트로넬올" in result.tokens
    assert normalize_name("시트로넬올\u200b") == normalize_name("시트로넬올")
    assert "unicode_format_normalized" in result.warnings


def test_near_typo_of_guarded_ingredient_fails_closed(vocab) -> None:
    result = parse("정제수, 향료료, 글리세린", vocab)
    assert "향료료" not in result.tokens
    assert not result.parse_complete
    assert "guarded_near_match:향료" in result.warnings


@pytest.mark.parametrize(
    "text,expected",
    [
        ("향료 *100,000ppm", "향료"),
        ("소듐하이드록사이드*100,000ppm", "소듐하이드록사이드"),
        ("병풀잎추출물0.2%", "병풀잎추출물"),
        ("아시아티코사이드#(2,000ppm)", "아시아티코사이드"),
        ("나팔수선화추출물(0.0025mg)", "나팔수선화추출물"),
    ],
)
def test_attached_concentration_annotation_is_stripped_only_from_known_base(
    vocab, text, expected
) -> None:
    result = parse(f"정제수, {text}, 글리세린", vocab)
    assert expected in result.tokens
    assert result.parse_complete


def test_unknown_footnote_like_fragment_is_unresolved(vocab) -> None:
    result = parse("정제수, **7가지핵심성분, 글리세린", vocab)
    assert "**7가지핵심성분" not in result.tokens
    assert not result.parse_complete
    assert "unresolved_annotation" in result.warnings


def test_orphan_mass_annotation_is_not_an_ingredient_token(vocab) -> None:
    result = parse("정제수, 나팔수선화추출물\n(0.0025mg), 향료", vocab)
    assert result.tokens == ("정제수", "나팔수선화추출물", "향료")
    assert result.parse_complete
    assert "(0.0025mg)" in result.dropped_headers


def test_known_starred_words_are_kept_before_unresolved_footnote_text(vocab) -> None:
    result = parse("정제수, 시트랄* 파네솔*, 제라니올 *설명문", vocab)
    assert {"정제수", "시트랄", "파네솔", "제라니올"} <= set(result.tokens)
    assert not result.parse_complete
    assert result.unresolved_fragments


def test_footnote_explanation_is_header_but_starred_ingredient_is_not(vocab) -> None:
    result = parse("*레티놀\n*표시: 원료 설명", vocab)
    assert result.tokens == ("레티놀",)
    assert result.dropped_headers == ("*표시: 원료 설명",)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("레티닐팔미\n테이트", "레티닐팔미테이트"),
        ("향\n료", "향료"),
        ("3-O-\n에틸아스코빅애씨드", "3-O-에틸아스코빅애씨드"),
        ("1,2-\n헥산다이올", "1,2-헥산다이올"),
    ],
)
def test_dictionary_proven_hard_wrap_is_joined(text, expected, vocab) -> None:
    result = parse(text, vocab)
    assert expected in result.tokens
    assert any(warning.startswith("wrapped_name_joined:") for warning in result.warnings)


def test_newline_between_two_valid_ingredients_remains_a_separator(vocab) -> None:
    assert parse("정제수\n향료", vocab).tokens == ("정제수", "향료")


def test_observed_extra_comma_typo_is_repaired_by_dictionary(vocab) -> None:
    result = parse("정제수, 1,2,-헥산다이올, 향료", vocab)
    assert "1,2-헥산다이올" in result.tokens
    assert any(w.startswith("numeric_comma_typo_repaired:") for w in result.warnings)


# ---------------------------------------------------------------------------
# no substring matching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,absent",
    [
        ("정제수, 페녹시에탄올, 글리세린", "에탄올"),
        ("정제수, 세테아릴알코올, 글리세린", "에탄올"),
        ("정제수, 카프릴로일살리실릭애씨드", "살리실릭애씨드"),
        ("정제수, 하이드롤라이즈드콜라겐", "콜라겐"),
    ],
)
def test_a_longer_name_never_yields_the_shorter_one(text, absent) -> None:
    """The filter matches exact tokens; a substring hit would exclude wrongly."""

    assert normalize_name(absent) not in keys(parse(text))


def test_space_segmentation_does_not_split_inside_a_known_name(vocab) -> None:
    result = parse("정제수 페녹시에탄올 글리세린", vocab)
    assert "에탄올" not in keys(result)
    assert "페녹시에탄올" in keys(result)


def test_retinal_spellings_are_not_merged(vocab) -> None:
    """``레틴알`` and ``레티날`` link only through an approved alias, not by shape."""

    assert keys(parse("정제수@레틴알@글리세린", vocab)) >= {"레틴알"}
    assert "레티날" not in keys(parse("정제수@레틴알@글리세린", vocab))


# ---------------------------------------------------------------------------
# headers, disclaimers, unknown text
# ---------------------------------------------------------------------------


def test_a_bracketed_component_label_is_not_an_ingredient(vocab) -> None:
    result = parse("[토너] 정제수, 글리세린", vocab)
    assert "[토너]" not in result.tokens
    assert "[토너]" in result.dropped_headers
    assert "정제수" in result.tokens


def test_an_english_product_title_is_not_an_ingredient(vocab) -> None:
    result = parse("EL19 - VITAMIN ENRICHED EYE BASE\n정제수 [] 글리세린 [] 향료", vocab)
    assert "EL19 - VITAMIN ENRICHED EYE BASE" in result.dropped_headers
    assert keys(result) == {"정제수", "글리세린", "향료"}


def test_a_disclaimer_is_separated_from_the_last_ingredient(vocab) -> None:
    """The boilerplate joins the final ingredient with only a space."""

    result = parse(
        "정제수 [] 글리세린 [] 향료 제공된 성분은 동일 제품이라도 변경될 수 있습니다.",
        vocab,
    )
    assert "향료" in keys(result)
    assert result.dropped_disclaimers
    assert "disclaimer_stripped" in result.warnings


@pytest.mark.parametrize(
    "text",
    [
        "[토너]",
        "전성분:",
        "제공된 성분은 변경될 수 있습니다",
    ],
)
def test_nonempty_metadata_only_input_is_never_parse_complete(text, vocab) -> None:
    result = parse(text, vocab)

    assert result.tokens == ()
    assert not result.parse_complete
    assert "nonempty_zero_token" in result.warnings


def test_unknown_text_is_preserved_not_deleted(vocab) -> None:
    """Nothing is thrown away without a record; free-form deletion is the risk."""

    result = parse("정제수 이것은알수없는긴문장입니다 그리고또다른것 향료", vocab)
    assert "향료" in keys(result)
    assert result.unresolved_fragments
    assert not result.parse_complete


def test_a_lone_unknown_word_between_known_ones_becomes_a_token(vocab) -> None:
    """Its boundaries are determined by the matches on either side."""

    result = parse("정제수 포타슘알룸 글리세린", vocab)
    assert {"정제수", "글리세린"} <= keys(result)
    assert "포타슘알룸" in keys(result)


@pytest.mark.parametrize(
    "text",
    [
        "미확인원료 정제수 글리세린",
        "정제수 글리세린 미확인원료",
        "미확인원료",
    ],
)
def test_unbounded_unknown_text_is_never_promoted_to_an_ingredient(text, vocab) -> None:
    result = parse(text, vocab)
    assert "미확인원료" not in result.tokens
    assert result.unresolved_fragments
    assert not result.parse_complete


def test_ambiguous_space_segmentation_fails_closed() -> None:
    vocabulary = IngredientVocabulary(
        keys=frozenset({"실리카", "페녹시에탄올", "실리카페녹시에탄올"})
    )
    result = parse("실리카 페녹시에탄올", vocabulary)
    assert result.tokens == ()
    assert result.unresolved_fragments == ("실리카 페녹시에탄올",)
    assert "ambiguous_space_segmentation" in result.warnings


def test_authoritative_one_character_name_is_not_silently_dropped() -> None:
    vocabulary = IngredientVocabulary(keys=frozenset({"정제수", "금", "글리세린"}))
    result = parse("정제수 금 글리세린", vocabulary)
    assert result.tokens == ("정제수", "금", "글리세린")
    assert result.parse_complete


def test_space_segmentation_can_be_disabled(vocab) -> None:
    settings = dict(SETTINGS)
    settings["space_segmentation"] = {"enabled": False}
    result = tokenize_ingredients_detailed("정제수 향료", settings, vocab)
    assert result.tokens == ("정제수향료",)
    assert result.detected_format == "single_token"


def test_an_unknown_fragment_in_a_delimited_list_is_still_a_token() -> None:
    """A delimiter established the boundary, so the name need not be known."""

    result = parse("정제수, 완전히새로운성분, 향료")
    assert "완전히새로운성분" in result.tokens


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "정제수, 글리세린, 향료",
        "정제수@글리세린@향료",
        "정제수 [] 글리세린 [] 향료",
        "정제수 변성알코올 살리실릭애씨드",
        "[토너] 정제수, 글리세린\n[크림] 정제수@향료@리모넨",
    ],
)
def test_the_same_input_always_parses_the_same_way(text, vocab) -> None:
    first = parse(text, vocab)
    second = parse(text, vocab)
    assert first.tokens == second.tokens
    assert first.detected_format == second.detected_format
    assert first.warnings == second.warnings
    assert first.unresolved_fragments == second.unresolved_fragments


# ---------------------------------------------------------------------------
# vocabulary construction
# ---------------------------------------------------------------------------


def test_vocabulary_rejects_parser_artifacts(tmp_path) -> None:
    """``catalog_frequency`` holds whatever the tokenizer emitted.

    A previous parse of ``향료 *100,000ppm`` left ``향료*100`` behind.  Feeding
    that back as a known name teaches the segmenter the original mistake.
    """

    frequency = tmp_path / "catalog_frequency.jsonl"
    frequency.write_text(
        "\n".join(
            json.dumps({"token": t, "product_count": 1}, ensure_ascii=False)
            for t in ("향료*100", "**pdrn", "정제수", "123")
        ),
        encoding="utf-8",
    )
    vocabulary = build_vocabulary(catalog_frequency=frequency)
    assert "정제수" in vocabulary.keys
    assert "향료*100" not in vocabulary.keys
    assert "**pdrn" not in vocabulary.keys
    assert "123" not in vocabulary.keys


def test_default_vocabulary_excludes_catalog_frequency() -> None:
    """It is generated by the tokenizer under test, so using it is circular."""

    vocabulary = default_vocabulary(PROJECT_ROOT, SETTINGS)
    assert "향료*100" not in vocabulary.keys
    assert "정제수" in vocabulary.keys


def test_frequency_reader_uses_the_same_vocabulary_aware_tokenizer(tmp_path) -> None:
    article = tmp_path / "articles.jsonl"
    article.write_text(
        json.dumps(
            {"source_product_id": "A1", "ingredients_raw": "정제수 향료 레티놀"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    config = {
        "sources": {"catalog_articles": {"path": "articles.jsonl", "field": "ingredients_raw"}},
        "normalization": SETTINGS,
    }
    vocabulary = IngredientVocabulary(keys=frozenset({"정제수", "향료", "레티놀"}))
    counts, positions = _read_catalog_frequency(config, tmp_path, vocabulary)
    assert counts == {"정제수": 1, "향료": 1, "레티놀": 1}
    assert positions == {"정제수": [1], "향료": [2], "레티놀": [3]}


def test_default_vocabulary_is_root_isolated_and_ignores_label_only_keys(tmp_path) -> None:
    """A second root and a downstream label store must not teach the parser."""

    root = tmp_path / "root"
    (root / "data" / "interim" / "ingredient_knowledge").mkdir(parents=True)
    (root / "config").mkdir(parents=True)
    (root / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl").write_text(
        json.dumps({"ingredient_key": "잘못잘린라벨키"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (root / "data" / "interim" / "ingredient_knowledge" / "knowledge_base.jsonl").write_text(
        json.dumps(
            {"korean_name": "고유한성분", "aliases": ["고유한성분별칭"]},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "config" / "survey.yaml").write_text("avoid_groups: {}\n", encoding="utf-8")

    isolated = default_vocabulary(root, SETTINGS)
    assert "고유한성분" in isolated.keys
    assert "고유한성분별칭" in isolated.keys
    assert "잘못잘린라벨키" not in isolated.keys
    assert "정제수" not in isolated.keys, "the installed knowledge base leaked in"


# ---------------------------------------------------------------------------
# real-data regression
# ---------------------------------------------------------------------------


def test_canonical_label_store_is_untouched() -> None:
    import hashlib

    path = PROJECT_ROOT / "data" / "interim" / "ingredient_knowledge" / "axis_labels.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SNAPSHOT_AXIS_LABELS_SHA256


@pytest.mark.parametrize(
    "product_id,expected",
    [
        ("A000000152514", ("변성알코올", "살리실릭애씨드", "락틱애씨드")),
        ("A000000259074", ("레틴알",)),
        (
            "A000000156837",
            ("레티닐팔미테이트", "향료", "리모넨", "리날룰", "시트로넬올", "제라니올"),
        ),
    ],
)
def test_real_products_yield_their_hard_filter_ingredients(
    articles, vocab, product_id, expected
) -> None:
    """These three products lost every listed ingredient to the comma-only parser."""

    result = parse(articles[product_id], vocab)
    found = keys(result)
    for name in expected:
        assert normalize_name(name) in found, f"{product_id}: {name} missing"


def test_the_three_products_used_to_lose_those_ingredients(articles) -> None:
    """Without a vocabulary the space-separated list still yields nothing.

    Guards the premise: if this ever passes, the regression above is no longer
    testing what it claims to.
    """

    assert parse(articles["A000000152514"], None).tokens == ()


@pytest.mark.parametrize(
    "product_id,expected_format",
    [
        ("A000000152514", "space"),
        ("A000000259074", "at"),
        # A header line makes this one ``empty_bracket+newline``; the separator
        # that matters is still the bracket.
        ("A000000156837", "empty_bracket"),
    ],
)
def test_real_products_detect_their_format(
    articles, vocab, product_id, expected_format
) -> None:
    assert expected_format in parse(articles[product_id], vocab).detected_format.split("+")


def test_no_confirmable_safety_ingredient_is_lost(articles, vocab) -> None:
    """The whole point: an ingredient plainly present in the raw text must not
    vanish from the parsed tokens, or the hard filter fails open.

    Presence is confirmed by an independent split on every delimiter *and*
    whitespace, then compared on exact normalised equality — never substring,
    so ``페녹시에탄올`` cannot masquerade as ``에탄올``.
    """

    survey = yaml.safe_load(
        (PROJECT_ROOT / "config" / "survey.yaml").read_text(encoding="utf-8")
    )
    guarded = {
        group: {
            normalize_name(name)
            for entry in survey[group].values()
            for name in entry["ingredients"]
        }
        for group in ("avoid_groups", "safety_exclusions")
    }

    def independently_visible_keys(raw: str) -> set[str]:
        # Independent oracle: split only explicit list delimiters, preserve
        # commas inside parentheses, then compare whole fields or individual
        # whitespace words by exact normalised equality.  This catches hard
        # wraps (`향\n료`) without treating `필리핀 오렌지 껍질 오일` as the
        # shorter ingredient `오렌지껍질오일`.
        protected: list[str] = []
        depth = 0
        for char in raw:
            if char in "(（":
                depth += 1
            elif char in ")）" and depth:
                depth -= 1
            protected.append("\x00" if char == "," and depth else char)
        fields = re.split(r"(?<!\d),|,(?!\d)|[·@]|\[\]", "".join(protected))
        visible: set[str] = set()
        for field in fields:
            field = field.replace("\x00", ",").strip(" \t\r\n\"'“”*+#†‡※")
            if not field:
                continue
            base = re.split(r"[\[(（]", field, maxsplit=1)[0]
            visible.add(normalize_name(base))
            for word in re.split(r"\s+", field):
                word = word.strip("\"'“”*+#†‡※")
                word = re.sub(
                    r"\s*[*+#†‡※]*\s*[\d,.]+\s*(?:%|ppm|ppb|iu(?:/g)?|mg|mcg|[μµ]g|ug|g|ml)\s*$",
                    "",
                    word,
                    flags=re.IGNORECASE,
                ).strip()
                word = re.split(r"[\[(（]", word, maxsplit=1)[0]
                word = word.strip("\"'“”*+#†‡※")
                if word:
                    visible.add(normalize_name(word))
        return visible

    misses: dict[str, list[tuple[str, str]]] = {
        "avoid_groups": [],
        "safety_exclusions": [],
    }
    for product_id, raw in articles.items():
        parsed = keys(parse(raw, vocab))
        visible = independently_visible_keys(raw)
        for group, names in guarded.items():
            for name in (visible & names) - parsed:
                misses[group].append((product_id, name))

    assert misses == {"avoid_groups": [], "safety_exclusions": []}


@pytest.mark.parametrize(
    "product_id,expected",
    [
        ("A000000249480", "레티닐팔미테이트"),
        ("A000000204949", "레티놀"),
        ("A000000198892", "레티놀"),
        ("A000000245960", "레티놀"),
        ("A000000232250", "레티놀"),
        ("A000000203033", "레티닐팔미테이트"),
        ("A000000122212", "향료"),
    ],
)
def test_real_products_do_not_lose_annotated_or_wrapped_safety_names(
    articles, vocab, product_id, expected
) -> None:
    assert normalize_name(expected) in keys(parse(articles[product_id], vocab))


@pytest.mark.parametrize(
    "product_id,expected,warning_prefix",
    [
        ("A000000006564", "에탄올", "inline_annotation_fragment_stripped"),
        ("A000000141309", "알란토인", "unicode_format_normalized"),
        ("A000000149953", "페룰릭애씨드", "exact_spelling_repaired:"),
        ("A000000160650", "1,2-헥산다이올", "spaced_numeric_comma_repaired:"),
        ("A000000163496", "토코페롤", "dictionary_period_delimiter"),
        ("A000000184060", "레티놀", "disclaimer_stripped"),
        ("A000000229498", "정제수", "inline_list_prefix_stripped"),
        ("A000000257541", "글루타티온", "wrapped_name_joined:"),
    ],
)
def test_real_products_with_proven_formatting_artifacts_are_recovered(
    articles, vocab, product_id, expected, warning_prefix
) -> None:
    """Only dictionary/config-proven repairs may turn a held row complete."""

    result = parse(articles[product_id], vocab)
    assert result.parse_complete
    assert normalize_name(expected) in keys(result)
    assert any(warning.startswith(warning_prefix) for warning in result.warnings)


@pytest.mark.parametrize(
    "product_id,component_names",
    [
        ("A000000224581", ("프로즌 크림", "프로즌 토너", "프로즌 세럼")),
        ("A000000234380", ("본품", "증정")),
        ("A000000247776", ("어니언 겔크림 플러스", "어니언 패드")),
    ],
)
def test_real_multi_formula_articles_stay_fail_closed(
    articles, vocab, product_id, component_names
) -> None:
    """Several formulae must not be blended until the main boundary is known."""

    result = parse(articles[product_id], vocab)
    assert not result.parse_complete
    assert "component_boundary_unresolved" in result.warnings
    boundary = " ".join(result.unresolved_fragments)
    for component in component_names:
        assert component in boundary
