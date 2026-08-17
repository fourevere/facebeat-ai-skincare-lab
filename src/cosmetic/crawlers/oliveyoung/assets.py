"""Immutable representative-image archive and provenance manifest."""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from cosmetic.common.http import CapturedResponse
from cosmetic.common.io import append_jsonl_idempotent

_ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "webp", "avif"}
_MIME_EXTENSION = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/avif": "avif",
}


@dataclass(frozen=True, slots=True)
class ImageArchiveResult:
    path: Path
    written: bool
    manifest_written: bool


def _extension(response: CapturedResponse) -> str:
    content_type = response.headers.get("content-type") or response.headers.get("Content-Type", "")
    mime = content_type.split(";", 1)[0].strip().casefold()
    if mime in _MIME_EXTENSION:
        return _MIME_EXTENSION[mime]
    suffix = Path(urlparse(response.final_url).path).suffix.lstrip(".").casefold()
    return suffix if suffix in _ALLOWED_EXTENSIONS else "jpg"


def archive_representative_image(
    response: CapturedResponse,
    *,
    source_product_id: str,
    source_url: str,
    image_root: Path,
    manifest_path: Path,
    project_root: Path,
) -> ImageArchiveResult:
    """Store validated image bytes by SHA-256 and append a source manifest row."""

    content_type = response.headers.get("content-type") or response.headers.get("Content-Type", "")
    if not str(content_type).casefold().startswith("image/"):
        raise ValueError(f"image response has unexpected content type: {content_type!r}")
    if len(response.content) < 100:
        raise ValueError(f"image response is too small: {len(response.content)} bytes")
    digest = hashlib.sha256(response.content).hexdigest()
    date_part = response.fetched_at.strftime("%Y%m%d")
    path = image_root / date_part / f"{digest}.{_extension(response)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    written = False
    if not path.exists():
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(response.content)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
                written = True
            except FileExistsError:
                written = False
        finally:
            temporary.unlink(missing_ok=True)

    try:
        portable_path = path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        portable_path = path.resolve().as_posix()
    row = {
        "source": "oliveyoung",
        "source_product_id": source_product_id,
        "role": "representative",
        "source_url": source_url,
        "final_url": response.final_url,
        "sha256": digest,
        "mime_type": str(content_type).split(";", 1)[0],
        "byte_size": len(response.content),
        "local_path": portable_path,
        "fetched_at": response.fetched_at.isoformat(),
    }
    summary = append_jsonl_idempotent(
        manifest_path,
        [row],
        key_fields=("source_product_id", "source_url", "sha256"),
    )
    return ImageArchiveResult(path=path, written=written, manifest_written=summary.written == 1)
