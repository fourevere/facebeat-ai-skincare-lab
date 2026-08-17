"""Immutable JSON wrapper storage for captured HTTP responses.

The store never interprets or sanitizes ``_body``.  Only metadata is validated
and scrubbed before an exclusive, no-overwrite write.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from datetime import datetime
from cosmetic.common.compat import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from cosmetic.common.paths import RAW_DATA_DIR
from cosmetic.common.schema import Source


class RawKind(StrEnum):
    """Raw artifact families accepted by the pipeline."""

    RANKING = "ranking"
    PRODUCT = "product"
    REVIEW = "review"


class RawCollector(StrEnum):
    """How a snapshot was captured."""

    HAR = "har"
    MANUAL = "manual"
    SCRIPT = "script"


class RawContractError(ValueError):
    """Raised when input or an on-disk snapshot violates the raw contract."""


class RawMeta(BaseModel):
    """Validated metadata stored next to an untouched response body."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    url: str = Field(min_length=1, max_length=8192)
    method: str
    params: dict[str, Any] = Field(default_factory=dict)
    status: int = Field(ge=100, le=599)
    fetched_at: datetime
    collector: RawCollector
    page: int = Field(default=1, ge=1)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("url must be an absolute http(s) URL")
        return value

    @field_validator("method", mode="before")
    @classmethod
    def normalize_method(cls, value: object) -> str:
        method = str(value).upper()
        if method not in {"GET", "POST"}:
            raise ValueError("method must be GET or POST")
        return method

    @field_validator("fetched_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("fetched_at must include a timezone offset")
        return value


@dataclass(frozen=True, slots=True)
class RawWriteResult:
    """Outcome of a no-overwrite write."""

    path: Path
    written: bool

    @property
    def skipped(self) -> bool:
        return not self.written


@dataclass(frozen=True, slots=True)
class RawRecord:
    """One validated raw snapshot yielded by :func:`iter_raw`."""

    path: Path
    source: Source
    kind: RawKind
    id: str
    page: int
    meta: dict[str, Any]
    body: Any


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_RANKING_PAGE_ID = re.compile(
    r"_(?P<page>[1-9][0-9]*)"
    r"(?:_snapshot_[0-9a-f]{12}|_http[1-5][0-9]{2}_[0-9a-f]{12})?$",
    re.IGNORECASE,
)
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_SENSITIVE_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "cookies",
        "set-cookie",
        "api-key",
        "x-api-key",
        "x-auth-token",
        "x-access-token",
        "access-token",
        "refresh-token",
        "id-token",
        "csrf-token",
        "x-csrf-token",
        "xsrf-token",
        "x-xsrf-token",
        "session",
        "session-id",
        "signature",
        "true-client-ip",
        "x-client-ip",
        "x-forwarded-for",
        "x-real-ip",
        "cf-connecting-ip",
        "forwarded",
    }
)
_DROP = object()


def _enum_value(value: Source | RawKind | str, enum_type: type[Source] | type[RawKind]) -> str:
    try:
        return enum_type(value).value
    except ValueError as exc:
        raise RawContractError(f"unsupported {enum_type.__name__}: {value}") from exc


def _validate_id(value: str) -> str:
    if not _SAFE_ID.fullmatch(value):
        raise RawContractError(
            "id must start with an ASCII letter or digit and contain only letters, "
            "digits, '.', '_' or '-' (maximum 200 characters)"
        )
    if value.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise RawContractError(f"id is a reserved Windows filename: {value}")
    return value


def _validate_page(page: int) -> int:
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise RawContractError("page must be an integer greater than or equal to 1")
    return page


def ranking_raw_id(category_id: str, page: int) -> str:
    """Return the only supported logical ID for a category ranking page."""

    safe_category_id = _validate_id(category_id)
    resolved_page = _validate_page(page)
    return _validate_id(f"{safe_category_id}_{resolved_page}")


def _validate_ranking_page_id(id: str, page: int) -> None:
    """Require ranking IDs to encode the same page stored in ``_meta.page``.

    Success payload variants and non-2xx quarantine IDs retain the base
    ``{category_id}_{page}`` prefix, so they remain valid immutable snapshots.
    """

    match = _RANKING_PAGE_ID.search(id)
    if match is None or int(match.group("page")) != page:
        raise RawContractError(
            "ranking id must end with '_{page}' and match _meta.page "
            "(before an optional snapshot/http hash suffix)"
        )


def _validate_raw_key(kind: RawKind, id: str, page: int) -> tuple[str, int]:
    safe_id = _validate_id(id)
    resolved_page = _validate_page(page)
    if kind is RawKind.RANKING:
        _validate_ranking_page_id(safe_id, resolved_page)
    return safe_id, resolved_page


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value).strip().casefold()).strip("-")


def _is_sensitive_name(value: object) -> bool:
    name = _normalize_name(value)
    return name in _SENSITIVE_NAMES or name == "token" or name.endswith("-token")


def _scrub_url(value: str) -> str:
    """Remove secret-bearing query parameters without otherwise rewriting a URL."""

    parts = urlsplit(value)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    kept = [(key, item) for key, item in pairs if not _is_sensitive_name(key)]
    if len(kept) == len(pairs):
        return value
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def _scrub_meta_value(value: Any, *, key: str | None = None) -> Any:
    if key is not None and _is_sensitive_name(key):
        return _DROP
    if isinstance(value, Mapping):
        # HAR header entries use {"name": "Authorization", "value": "..."}.
        header_name = value.get("name")
        if header_name is not None and _is_sensitive_name(header_name):
            return _DROP
        clean: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            item_key = str(raw_key)
            item = _scrub_meta_value(raw_value, key=item_key)
            if item is not _DROP:
                clean[item_key] = item
        return clean
    if isinstance(value, (list, tuple)):
        clean_items = []
        for item in value:
            clean = _scrub_meta_value(item)
            if clean is not _DROP:
                clean_items.append(clean)
        return clean_items
    if key == "url" and isinstance(value, str):
        return _scrub_url(value)
    return value


def sanitize_meta(meta: RawMeta | Mapping[str, Any]) -> dict[str, Any]:
    """Return a new metadata mapping with sensitive values removed recursively."""

    original = meta.model_dump(mode="json") if isinstance(meta, RawMeta) else dict(meta)
    scrubbed = _scrub_meta_value(original)
    if not isinstance(scrubbed, dict):
        raise RawContractError("meta must be a mapping")
    return scrubbed


def _filename(kind: RawKind, id: str, page: int) -> str:
    # The original contract names page 1 as {id}.json.  Later product/review
    # pages need a suffix so (id, page) remains a real no-overwrite key.
    if page == 1 or kind is RawKind.RANKING:
        return f"{id}.json"
    return f"{id}__p{page:04d}.json"


def _existing_path(
    root: Path,
    source: Source,
    kind: RawKind,
    id: str,
    page: int,
) -> Path | None:
    filename = _filename(kind, id, page)
    source_dir = root / source.value
    if not source_dir.exists():
        return None
    matches = sorted(source_dir.glob(f"[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]/{kind.value}/{filename}"))
    return matches[0] if matches else None


def exists(
    source: Source | str,
    kind: RawKind | str,
    id: str,
    page: int,
    *,
    root: Path = RAW_DATA_DIR,
) -> bool:
    """Return whether the logical ``(source, kind, id, page)`` already exists."""

    resolved_source = Source(_enum_value(source, Source))
    resolved_kind = RawKind(_enum_value(kind, RawKind))
    safe_id, resolved_page = _validate_raw_key(resolved_kind, id, page)
    return (
        _existing_path(root, resolved_source, resolved_kind, safe_id, resolved_page)
        is not None
    )


def find_raw_path(
    source: Source | str,
    kind: RawKind | str,
    id: str,
    page: int,
    *,
    root: Path = RAW_DATA_DIR,
) -> Path | None:
    """Return the immutable path for a logical key, if it already exists."""

    resolved_source = Source(_enum_value(source, Source))
    resolved_kind = RawKind(_enum_value(kind, RawKind))
    safe_id, resolved_page = _validate_raw_key(resolved_kind, id, page)
    return _existing_path(root, resolved_source, resolved_kind, safe_id, resolved_page)


def write_raw(
    source: Source | str,
    kind: RawKind | str,
    id: str,
    meta: RawMeta | Mapping[str, Any],
    body: Any,
    *,
    root: Path = RAW_DATA_DIR,
) -> RawWriteResult:
    """Write one immutable raw response; return ``written=False`` on duplicate."""

    resolved_source = Source(_enum_value(source, Source))
    resolved_kind = RawKind(_enum_value(kind, RawKind))
    scrubbed = sanitize_meta(meta)
    try:
        validated_meta = RawMeta.model_validate(scrubbed)
    except ValidationError as exc:
        raise RawContractError(str(exc)) from exc

    page = validated_meta.page
    safe_id, page = _validate_raw_key(resolved_kind, id, page)
    found = _existing_path(root, resolved_source, resolved_kind, safe_id, page)
    if found is not None:
        return RawWriteResult(path=found, written=False)

    date_part = validated_meta.fetched_at.strftime("%Y%m%d")
    target = root / resolved_source.value / date_part / resolved_kind.value / _filename(
        resolved_kind, safe_id, page
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "_meta": validated_meta.model_dump(mode="json"),
        "_body": body,
    }
    try:
        payload = (json.dumps(envelope, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(
            "utf-8"
        )
    except (TypeError, ValueError) as exc:
        raise RawContractError(f"body and meta must be JSON-compatible: {exc}") from exc

    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            return RawWriteResult(path=target, written=False)
        return RawWriteResult(path=target, written=True)
    finally:
        temporary.unlink(missing_ok=True)


def _logical_id(path: Path, kind: RawKind, page: int) -> str:
    stem = path.stem
    suffix = f"__p{page:04d}"
    if kind is not RawKind.RANKING and page > 1 and stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def iter_raw(
    source: Source | str,
    kind: RawKind | str,
    date: str | None = None,
    *,
    root: Path = RAW_DATA_DIR,
) -> Generator[RawRecord, None, None]:
    """Yield validated snapshots in deterministic date/path order."""

    resolved_source = Source(_enum_value(source, Source))
    resolved_kind = RawKind(_enum_value(kind, RawKind))
    if date is not None:
        if not re.fullmatch(r"\d{8}", date):
            raise RawContractError("date must use YYYYMMDD")
        try:
            datetime.strptime(date, "%Y%m%d")
        except ValueError as exc:
            raise RawContractError("date must be a real calendar date") from exc
        date_dirs = [root / resolved_source.value / date]
    else:
        source_dir = root / resolved_source.value
        date_dirs = sorted(path for path in source_dir.glob("[0-9]" * 8) if path.is_dir())

    for date_dir in date_dirs:
        artifact_dir = date_dir / resolved_kind.value
        if not artifact_dir.exists():
            continue
        for path in sorted(artifact_dir.glob("*.json")):
            try:
                envelope = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(envelope, dict) or set(envelope) != {"_meta", "_body"}:
                    raise RawContractError("top level must contain exactly _meta and _body")
                meta = envelope["_meta"]
                if not isinstance(meta, dict):
                    raise RawContractError("_meta must be an object")
                if sanitize_meta(meta) != meta:
                    raise RawContractError("_meta contains a sensitive field")
                validated_meta = RawMeta.model_validate(meta)
            except (OSError, json.JSONDecodeError, ValidationError, RawContractError) as exc:
                raise RawContractError(f"invalid raw snapshot {path}: {exc}") from exc

            expected_date = validated_meta.fetched_at.strftime("%Y%m%d")
            if date_dir.name != expected_date:
                raise RawContractError(
                    f"invalid raw snapshot {path}: path date differs from fetched_at"
                )
            logical_id = _logical_id(path, resolved_kind, validated_meta.page)
            logical_id, _ = _validate_raw_key(
                resolved_kind, logical_id, validated_meta.page
            )
            expected_name = _filename(resolved_kind, logical_id, validated_meta.page)
            if path.name != expected_name:
                raise RawContractError(f"invalid raw snapshot {path}: filename/page mismatch")
            yield RawRecord(
                path=path,
                source=resolved_source,
                kind=resolved_kind,
                id=logical_id,
                page=validated_meta.page,
                meta=meta,
                body=envelope["_body"],
            )
