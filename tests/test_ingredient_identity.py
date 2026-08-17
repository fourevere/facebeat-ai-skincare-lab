"""Small, presentation-friendly tests for exact ingredient identity."""

from pathlib import Path

from cosmetic.preprocess.ingredient_identity import (
    load_mfds_identity_index,
    resolve_ingredient_identities,
)


def _write_dictionary(path: Path) -> None:
    path.write_text(
        "INGR_KOR_NAME,INGR_SYNONYM\n"
        '표준성분,"단일동의어,다른동의어"\n'
        "동의어와같은표준명,\n"
        "표준후보1,충돌동의어\n"
        "표준후보2,충돌동의어\n"
        '숫자표준,"에칠2,2-긴이름"\n'
        '숫자끝표준,"폴리소르베이트20,숫자다른동의어"\n',
        encoding="utf-8-sig",
    )


def test_identity_uses_exact_then_unique_synonym_and_blocks_conflicts(
    tmp_path: Path,
) -> None:
    dictionary = tmp_path / "mfds.csv"
    _write_dictionary(dictionary)
    index = load_mfds_identity_index(dictionary)
    rows = resolve_ingredient_identities(
        ["동의어와같은표준명", "단일동의어", "충돌동의어", "없는성분"], index
    )
    by_key = {row.observed_key: row for row in rows}

    assert by_key["동의어와같은표준명"].status == "exact_standard"
    assert by_key["단일동의어"].status == "approved_synonym"
    assert by_key["단일동의어"].canonical_key == "표준성분"
    assert by_key["충돌동의어"].status == "ambiguous"
    assert by_key["충돌동의어"].canonical_key is None
    assert by_key["없는성분"].status == "unmatched"


def test_identity_does_not_fuzzy_match_or_break_internal_comma(tmp_path: Path) -> None:
    dictionary = tmp_path / "mfds.csv"
    _write_dictionary(dictionary)
    index = load_mfds_identity_index(dictionary)
    rows = resolve_ingredient_identities(
        ["표준성", "에칠2,2-긴이름", "에칠2", "2-긴이름"], index
    )
    by_key = {row.observed_key: row for row in rows}

    assert by_key["표준성"].status == "unmatched"
    assert by_key["에칠2,2-긴이름"].canonical_key == "숫자표준"
    assert by_key["에칠2"].status == "unmatched"
    assert by_key["2-긴이름"].status == "unmatched"


def test_identity_splits_synonyms_next_to_a_number(tmp_path: Path) -> None:
    dictionary = tmp_path / "mfds.csv"
    _write_dictionary(dictionary)
    index = load_mfds_identity_index(dictionary)
    rows = resolve_ingredient_identities(
        ["폴리소르베이트20", "숫자다른동의어", "폴리소르베이트20,숫자다른동의어"],
        index,
    )
    by_key = {row.observed_key: row for row in rows}

    assert by_key["폴리소르베이트20"].canonical_key == "숫자끝표준"
    assert by_key["숫자다른동의어"].canonical_key == "숫자끝표준"
    assert by_key["폴리소르베이트20,숫자다른동의어"].status == "unmatched"
