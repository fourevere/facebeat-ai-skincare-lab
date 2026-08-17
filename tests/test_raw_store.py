from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from cosmetic.common.http import CapturedResponse
from cosmetic.common.raw_store import (
    RawContractError,
    RawKind,
    exists,
    find_raw_path,
    iter_raw,
    ranking_raw_id,
    write_raw,
)
from cosmetic.crawlers.base import archive_response


def _meta(*, page: int = 1, fetched_at: str = "2026-08-10T13:00:00+09:00") -> dict:
    return {
        "url": "https://example.test/items?access_token=secret&safe=1",
        "method": "GET",
        "params": {"safe": 1, "api_key": "remove-me"},
        "status": 200,
        "fetched_at": fetched_at,
        "collector": "script",
        "page": page,
    }


def test_write_iter_and_page_contract(tmp_path: Path) -> None:
    body_one = {"한글": [1, None, True], "unknown": {"key": "value"}}
    body_two = "{\"raw-looking-json\": true}"

    first = write_raw("oliveyoung", "product", "A000000000001", _meta(), body_one, root=tmp_path)
    second = write_raw(
        "oliveyoung", "product", "A000000000001", _meta(page=2), body_two, root=tmp_path
    )

    assert first.written is True
    assert first.path == tmp_path / "oliveyoung/20260810/product/A000000000001.json"
    assert second.path.name == "A000000000001__p0002.json"
    assert exists("oliveyoung", "product", "A000000000001", 1, root=tmp_path)
    assert exists("oliveyoung", "product", "A000000000001", 2, root=tmp_path)
    assert (
        find_raw_path("oliveyoung", "product", "A000000000001", 2, root=tmp_path)
        == second.path
    )
    records = list(iter_raw("oliveyoung", "product", root=tmp_path))
    assert [(record.id, record.page) for record in records] == [
        ("A000000000001", 1),
        ("A000000000001", 2),
    ]
    assert records[0].body == body_one
    assert records[1].body == body_two


def test_duplicate_is_skipped_without_overwrite_across_dates(tmp_path: Path) -> None:
    first = write_raw(
        "oliveyoung", "review", "A000000000001", _meta(), {"version": 1}, root=tmp_path
    )
    before = first.path.read_bytes()
    duplicate = write_raw(
        "oliveyoung",
        "review",
        "A000000000001",
        _meta(fetched_at="2026-08-11T13:00:00+09:00"),
        {"version": 2},
        root=tmp_path,
    )

    assert duplicate.skipped is True
    assert duplicate.path == first.path
    assert first.path.read_bytes() == before
    assert json.loads(first.path.read_text(encoding="utf-8"))["_body"] == {"version": 1}


def test_ranking_pages_use_category_page_ids_without_collision(tmp_path: Path) -> None:
    category_id = "1000001000100130001"
    page_one_id = ranking_raw_id(category_id, 1)
    page_two_id = ranking_raw_id(category_id, 2)

    first = write_raw(
        "oliveyoung", "ranking", page_one_id, _meta(page=1), {"page": 1}, root=tmp_path
    )
    second = write_raw(
        "oliveyoung", "ranking", page_two_id, _meta(page=2), {"page": 2}, root=tmp_path
    )
    duplicate = write_raw(
        "oliveyoung",
        "ranking",
        page_two_id,
        _meta(page=2, fetched_at="2026-08-11T13:00:00+09:00"),
        {"page": "changed"},
        root=tmp_path,
    )

    assert first.path.name == f"{category_id}_1.json"
    assert second.path.name == f"{category_id}_2.json"
    assert duplicate.skipped is True
    assert duplicate.path == second.path
    assert exists("oliveyoung", "ranking", page_one_id, 1, root=tmp_path)
    assert exists("oliveyoung", "ranking", page_two_id, 2, root=tmp_path)
    assert [(record.id, record.page) for record in iter_raw(
        "oliveyoung", "ranking", root=tmp_path
    )] == [(page_one_id, 1), (page_two_id, 2)]


@pytest.mark.parametrize(
    ("raw_id", "page"),
    [
        ("1000001000100130001_1", 2),
        ("1000001000100130001", 1),
        ("1000001000100130001_2_snapshot_0123456789ab", 1),
        ("1000001000100130001_2_http406_0123456789ab", 1),
    ],
)
def test_ranking_id_must_match_meta_page(
    tmp_path: Path, raw_id: str, page: int
) -> None:
    with pytest.raises(RawContractError, match="ranking id"):
        write_raw(
            "oliveyoung", "ranking", raw_id, _meta(page=page), {}, root=tmp_path
        )


def test_ranking_lookup_rejects_mismatched_page_instead_of_false_hit(
    tmp_path: Path,
) -> None:
    raw_id = ranking_raw_id("100000100010014", 1)
    write_raw("oliveyoung", "ranking", raw_id, _meta(page=1), {}, root=tmp_path)

    with pytest.raises(RawContractError, match="ranking id"):
        exists("oliveyoung", "ranking", raw_id, 2, root=tmp_path)


def test_iter_raw_rejects_ranking_filename_meta_page_mismatch(tmp_path: Path) -> None:
    raw_id = ranking_raw_id("100000100010015", 1)
    result = write_raw(
        "oliveyoung", "ranking", raw_id, _meta(page=1), {"page": 1}, root=tmp_path
    )
    envelope = json.loads(result.path.read_text(encoding="utf-8"))
    envelope["_meta"]["page"] = 2
    result.path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with pytest.raises(RawContractError, match="ranking id"):
        list(iter_raw("oliveyoung", "ranking", root=tmp_path))


def test_changed_success_payload_gets_content_addressed_snapshot(tmp_path: Path) -> None:
    def response(body: bytes, day: int) -> CapturedResponse:
        return CapturedResponse(
            request_url="https://example.test/product?id=A000000000001",
            final_url="https://example.test/product?id=A000000000001",
            method="GET",
            request_params={"id": "A000000000001"},
            request_json=None,
            status=200,
            fetched_at=datetime(2026, 8, day, 4, 0, tzinfo=timezone.utc),
            headers={"content-type": "application/json; charset=utf-8"},
            content=body,
            text=body.decode("utf-8"),
        )

    first = archive_response(
        response(b'{"version":1}', 10),
        kind=RawKind.PRODUCT,
        id="A000000000001",
        page=1,
        root=tmp_path,
    )
    changed = archive_response(
        response(b'{"version":2}', 11),
        kind=RawKind.PRODUCT,
        id="A000000000001",
        page=1,
        root=tmp_path,
    )

    assert first.path != changed.path
    assert "_snapshot_" in changed.path.stem
    assert json.loads(first.path.read_text(encoding="utf-8"))["_body"] == '{"version":1}'
    assert json.loads(changed.path.read_text(encoding="utf-8"))["_body"] == '{"version":2}'


def test_sensitive_meta_is_removed_but_body_and_input_are_untouched(tmp_path: Path) -> None:
    meta = _meta()
    meta["request_headers"] = [
        {"name": " Authorization ", "value": "Bearer top-secret"},
        {"name": "Accept", "value": "application/json"},
        {"name": "cOoKiE", "value": "cf_clearance=secret"},
    ]
    meta["response_headers"] = {"Set-Cookie": "session=secret", "Content-Type": "text/plain"}
    meta["response_headers"]["True-Client-IP"] = "192.0.2.1"
    meta["cookies"] = [{"name": "session", "value": "secret"}]
    original_meta = copy.deepcopy(meta)
    body = {"Authorization": "response data stays", "Cookie": "also stays"}

    result = write_raw("oliveyoung", "review", "A000000000001", meta, body, root=tmp_path)
    saved = json.loads(result.path.read_text(encoding="utf-8"))
    serialized_meta = json.dumps(saved["_meta"], ensure_ascii=False).casefold()

    assert "top-secret" not in serialized_meta
    assert "cf_clearance" not in serialized_meta
    assert "session=secret" not in serialized_meta
    assert "192.0.2.1" not in serialized_meta
    assert "access_token" not in saved["_meta"]["url"]
    assert saved["_meta"]["request_headers"] == [
        {"name": "Accept", "value": "application/json"}
    ]
    assert saved["_meta"]["response_headers"] == {"Content-Type": "text/plain"}
    assert saved["_body"] == body
    assert meta == original_meta


@pytest.mark.parametrize("unsafe_id", ["../escape", "a/b", "C:evil", "CON", ""])
def test_unsafe_id_is_rejected(tmp_path: Path, unsafe_id: str) -> None:
    with pytest.raises(RawContractError):
        write_raw("oliveyoung", "product", unsafe_id, _meta(), {}, root=tmp_path)
