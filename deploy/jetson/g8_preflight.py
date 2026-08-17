#!/usr/bin/env python3
"""Collect a sanitized G8 Jetson preflight report.

The report contains environment versions, stable check codes and counts only.
It never stores command output, a hostname, a user name, a frame, a survey,
an analysis identifier or a model payload.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import yaml


CONTRACT_VERSION = "g8-preflight-1.0.0"
EXPECTED_PYTHON = (3, 10, 12)
EXPECTED_OLLAMA_MODEL = "gemma3:4b"
ARTIFACT_KEYS = ("producer", "preprocess", "acne", "dry_oily", "facebeat")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("json_root_not_object")
    return value


def read_bundle_source(project_root: Path) -> tuple[str, dict[str, Any]]:
    """Read source identity from the extracted bundle, never from Git."""

    manifest = _read_object(project_root.resolve() / "BUNDLE_MANIFEST.json")
    source_commit = manifest.get("source_commit")
    if not isinstance(source_commit, str) or len(source_commit) != 40:
        raise ValueError("bundle_source_commit_invalid")
    try:
        int(source_commit, 16)
    except ValueError as exc:
        raise ValueError("bundle_source_commit_invalid") from exc
    return source_commit.lower(), manifest


def verify_declared_bundle(project_root: Path, manifest: Mapping[str, Any]) -> dict[str, int]:
    """Verify declared files while allowing venv/results created after extraction."""

    root = project_root.resolve()
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("bundle_files_invalid")
    checked = 0
    mismatches = 0
    for raw_relative, raw_facts in files.items():
        if not isinstance(raw_relative, str) or not isinstance(raw_facts, Mapping):
            mismatches += 1
            continue
        target = (root / raw_relative).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            mismatches += 1
            continue
        expected_size = raw_facts.get("size_bytes")
        expected_sha = raw_facts.get("sha256")
        if (
            not target.is_file()
            or not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or not isinstance(expected_sha, str)
        ):
            mismatches += 1
            continue
        if target.stat().st_size != expected_size or _sha256(target) != expected_sha:
            mismatches += 1
        checked += 1
    declared_count = manifest.get("file_count")
    count_matches = isinstance(declared_count, int) and not isinstance(
        declared_count, bool
    ) and declared_count == len(files)
    if not count_matches:
        mismatches += 1
    if manifest.get("source_dirty") is not False:
        mismatches += 1
    return {
        "declared_files": len(files),
        "checked_files": checked,
        "mismatches": mismatches,
    }


def _check(check_id: str, passed: bool, reason: str, **facts: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "check_id": check_id,
        "status": "pass" if passed else "fail",
        "reason": reason,
    }
    if facts:
        value["facts"] = facts
    return value


def _run_command(
    command: Sequence[str], *, cwd: Path, timeout_seconds: float
) -> tuple[int, str]:
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except (FileNotFoundError, PermissionError):
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    return int(result.returncode), result.stdout


def _first_json_object(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _module_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    if isinstance(version, str) and version:
        return version
    distribution = "Pillow" if name == "PIL" else name
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _jetson_model() -> str | None:
    path = Path("/proc/device-tree/model")
    if not path.is_file():
        return None
    value = path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")
    return value.strip()[:160] or None


def _jetpack_release() -> str | None:
    path = Path("/etc/nv_tegra_release")
    if not path.is_file():
        return None
    first = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return first[0][:240] if first else None


def _camera_path(source: object) -> Path | None:
    if isinstance(source, int) and not isinstance(source, bool):
        return Path(f"/dev/video{source}")
    if isinstance(source, str) and source.strip().isdigit():
        return Path(f"/dev/video{int(source.strip())}")
    return None


def _load_yaml_object(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("yaml_root_not_object")
    return value


def _artifact_check(project_root: Path) -> dict[str, Any]:
    root = project_root.resolve()
    runtime = _load_yaml_object(root / "config" / "jetson_runtime.yaml")
    adapter = _load_yaml_object(root / "config" / "photo_adapter.yaml")
    photo = runtime.get("photo")
    if not isinstance(photo, Mapping):
        raise ValueError("runtime_photo_paths_invalid")
    expected = {
        "producer": adapter.get("producer", {}).get("sha256"),
        "preprocess": adapter.get("preprocess", {}).get("sha256"),
        "acne": adapter.get("models", {}).get("acne", {}).get("sha256"),
        "dry_oily": adapter.get("models", {}).get("dry_oily", {}).get("sha256"),
        "facebeat": runtime.get("facebeat", {}).get("sha256"),
    }
    configured = {
        "producer": photo.get("producer"),
        "preprocess": photo.get("preprocess"),
        "acne": photo.get("acne_model"),
        "dry_oily": photo.get("dry_oily_model"),
        "facebeat": runtime.get("facebeat", {}).get("engine"),
    }
    checked = 0
    mismatches = 0
    for key in ARTIFACT_KEYS:
        relative = configured[key]
        expected_sha = expected[key]
        if not isinstance(relative, str) or not isinstance(expected_sha, str):
            mismatches += 1
            continue
        target = (root / relative).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            mismatches += 1
            continue
        if not target.is_file() or _sha256(target) != expected_sha:
            mismatches += 1
        checked += 1
    return {"artifact_count": len(ARTIFACT_KEYS), "checked": checked, "mismatches": mismatches}


def _catalog_check(project_root: Path) -> dict[str, Any]:
    path = (project_root.resolve() / "data" / "processed" / "catalog.sqlite").resolve()
    if not path.is_file():
        raise FileNotFoundError("catalog_missing")
    uri = f"{path.as_uri()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        products = connection.execute("SELECT COUNT(*) FROM products").fetchone()
        query_only = connection.execute("PRAGMA query_only").fetchone()
    finally:
        connection.close()
    return {
        "integrity_ok": bool(integrity and integrity[0] == "ok"),
        "product_count": int(products[0]) if products else 0,
        "opened_read_only": bool(query_only and int(query_only[0]) == 1),
    }


def _ollama_models(payload: object) -> set[str]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("models"), list):
        return set()
    names: set[str] = set()
    for item in payload["models"]:
        if not isinstance(item, Mapping):
            continue
        for key in ("name", "model"):
            value = item.get(key)
            if isinstance(value, str) and value:
                names.add(value)
    return names


def _ollama_exact_digest(payload: object) -> str | None:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("models"), list):
        return None
    for item in payload["models"]:
        if not isinstance(item, Mapping):
            continue
        names = {item.get("name"), item.get("model")}
        digest = item.get("digest")
        if EXPECTED_OLLAMA_MODEL in names and isinstance(digest, str):
            normalized = digest.removeprefix("sha256:").lower()
            if len(normalized) == 64:
                try:
                    int(normalized, 16)
                except ValueError:
                    return None
                return normalized
    return None


def _ollama_check(
    opener: Callable[..., Any] = urlopen, *, timeout_seconds: float = 5.0
) -> dict[str, Any]:
    request = Request("http://127.0.0.1:11434/api/tags", method="GET")
    try:
        with opener(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return {"reachable": False, "exact_model_present": False, "model_count": 0}
    models = _ollama_models(payload)
    return {
        "reachable": True,
        "exact_model_present": EXPECTED_OLLAMA_MODEL in models,
        "exact_model_digest": _ollama_exact_digest(payload),
        "model_count": len(models),
    }


def _memory_facts() -> dict[str, int | None]:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return {"memory_total_mb": None, "swap_total_mb": None}
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.replace(":", "").split()
        if len(fields) >= 2 and fields[1].isdigit():
            values[fields[0]] = int(fields[1])
    return {
        "memory_total_mb": values.get("MemTotal", 0) // 1024,
        "swap_total_mb": values.get("SwapTotal", 0) // 1024,
    }


def _os_release() -> str | None:
    path = Path("/etc/os-release")
    if not path.is_file():
        return None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        key, raw = line.split("=", 1)
        values[key] = raw.strip().strip('"')
    value = values.get("PRETTY_NAME") or values.get("VERSION_ID")
    return value[:160] if value else None


def _cuda_version() -> str | None:
    path = Path("/usr/local/cuda/version.json")
    if path.is_file():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            value = None
        if isinstance(value, Mapping):
            cuda = value.get("cuda")
            version = cuda.get("version") if isinstance(cuda, Mapping) else None
            if isinstance(version, str) and version:
                return version[:80]
    path = Path("/usr/local/cuda/version.txt")
    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return text[:80] or None
    return None


def _ollama_version() -> str | None:
    code, stdout = _run_command(
        ["ollama", "--version"], cwd=Path.cwd(), timeout_seconds=5.0
    )
    if code != 0:
        return None
    line = stdout.strip().splitlines()
    return line[0][:120] if line else None


def _storage_facts(path: Path) -> dict[str, int | None]:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return {"disk_total_mb": None, "disk_free_mb": None}
    return {
        "disk_total_mb": usage.total // (1024 * 1024),
        "disk_free_mb": usage.free // (1024 * 1024),
    }


def collect_preflight(
    project_root: Path,
    *,
    run_startup_check: bool = True,
    startup_timeout_seconds: float = 180.0,
    command_runner: Callable[..., tuple[int, str]] = _run_command,
    ollama_probe: Callable[..., dict[str, Any]] = _ollama_check,
) -> dict[str, Any]:
    """Collect checks without retaining raw probe output or exception messages."""

    root = project_root.resolve()
    checks: list[dict[str, Any]] = []
    try:
        source_commit, manifest = read_bundle_source(root)
        bundle = verify_declared_bundle(root, manifest)
        bundle_ok = bundle["mismatches"] == 0 and bundle["checked_files"] == bundle["declared_files"]
        checks.append(_check("bundle_integrity", bundle_ok, "bundle_verified" if bundle_ok else "bundle_mismatch", **bundle))
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        source_commit = "unavailable"
        checks.append(_check("bundle_integrity", False, "bundle_manifest_invalid"))

    is_linux = sys.platform.startswith("linux")
    model = _jetson_model()
    checks.append(
        _check(
            "jetson_platform",
            is_linux and model is not None,
            "jetson_detected" if is_linux and model is not None else "jetson_not_detected",
            architecture=platform.machine() or "unknown",
            device_model=model or "unknown",
            kernel_release=platform.release() or "unknown",
            jetpack_release=_jetpack_release() or "unknown",
            ubuntu_version=_os_release() or "unknown",
            cuda_version=_cuda_version() or "unknown",
            **_memory_facts(),
            **_storage_facts(root),
        )
    )

    python_ok = sys.version_info[:3] == EXPECTED_PYTHON
    checks.append(
        _check(
            "python_version",
            python_ok,
            "python_3_10_12" if python_ok else "python_version_mismatch",
            version=".".join(str(value) for value in sys.version_info[:3]),
        )
    )

    module_names = ("cv2", "mediapipe", "numpy", "tensorrt", "PIL")
    versions = {name: _module_version(name) for name in module_names}
    modules_ok = all(value is not None for value in versions.values())
    try:
        from cosmetic.runtime.tensorrt_runner import cuda_device_count

        cuda_available = cuda_device_count() > 0
    except (ImportError, OSError):
        cuda_available = False
    checks.append(
        _check(
            "runtime_imports",
            modules_ok and cuda_available,
            "runtime_imports_cuda_ok" if modules_ok and cuda_available else "runtime_import_or_cuda_failed",
            versions=versions,
            cuda_available=cuda_available,
        )
    )

    try:
        artifact = _artifact_check(root)
        artifact_ok = artifact["mismatches"] == 0 and artifact["checked"] == artifact["artifact_count"]
        checks.append(_check("artifact_allowlist", artifact_ok, "artifact_hashes_match" if artifact_ok else "artifact_hash_mismatch", **artifact))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        checks.append(_check("artifact_allowlist", False, "artifact_check_failed"))

    try:
        runtime = _load_yaml_object(root / "config" / "jetson_runtime.yaml")
        camera = runtime.get("camera")
        source = camera.get("source") if isinstance(camera, Mapping) else None
        device = _camera_path(source)
        exists = bool(device and device.exists())
        readable = bool(device and os.access(device, os.R_OK))
        writable = bool(device and os.access(device, os.W_OK))
        camera_ok = exists and readable and writable
        checks.append(
            _check(
                "camera_device",
                camera_ok,
                "camera_device_access_ok" if camera_ok else "camera_device_unavailable",
                exists=exists,
                readable=readable,
                writable=writable,
            )
        )
    except (FileNotFoundError, OSError, ValueError):
        checks.append(_check("camera_device", False, "camera_policy_invalid"))

    ollama = ollama_probe()
    ollama["version"] = _ollama_version()
    ollama_ok = bool(ollama.get("reachable") and ollama.get("exact_model_present"))
    checks.append(_check("ollama_model", ollama_ok, "ollama_model_ready" if ollama_ok else "ollama_model_unavailable", **ollama))

    try:
        catalog = _catalog_check(root)
        catalog_ok = bool(
            catalog["integrity_ok"]
            and catalog["opened_read_only"]
            and catalog["product_count"] == 1439
        )
        checks.append(_check("catalog_sqlite", catalog_ok, "catalog_ready" if catalog_ok else "catalog_invalid", **catalog))
    except (FileNotFoundError, OSError, sqlite3.Error, ValueError):
        checks.append(_check("catalog_sqlite", False, "catalog_check_failed"))

    if run_startup_check:
        command = [str(root / "deploy" / "jetson" / "run_runtime.sh"), "--check"]
        return_code, stdout = command_runner(
            command, cwd=root, timeout_seconds=startup_timeout_seconds
        )
        health = _first_json_object(stdout)
        camera = health.get("camera") if isinstance(health, Mapping) else None
        startup_ok = bool(
            return_code == 0
            and isinstance(health, Mapping)
            and health.get("ready") is True
            and health.get("models_loaded") is True
            and health.get("cuda_available") is True
            and isinstance(camera, Mapping)
            and camera.get("opened") is True
            and camera.get("has_fresh_frame") is True
        )
        checks.append(
            _check(
                "runtime_startup",
                startup_ok,
                "runtime_startup_ready" if startup_ok else "runtime_startup_failed",
                return_code=return_code,
                ready=bool(isinstance(health, Mapping) and health.get("ready") is True),
                models_loaded=bool(isinstance(health, Mapping) and health.get("models_loaded") is True),
                camera_fresh=bool(isinstance(camera, Mapping) and camera.get("has_fresh_frame") is True),
            )
        )
    else:
        checks.append(_check("runtime_startup", False, "runtime_startup_not_run"))

    failed = sum(check["status"] != "pass" for check in checks)
    return {
        "contract_version": CONTRACT_VERSION,
        "created_at": _utc_now(),
        "source_commit": source_commit,
        "status": "pass" if failed == 0 else "fail",
        "summary": {
            "check_count": len(checks),
            "passed": len(checks) - failed,
            "failed": failed,
        },
        "checks": checks,
        "privacy": {
            "stored_frames": 0,
            "stored_survey_responses": 0,
            "stored_analysis_ids": 0,
            "stored_raw_payloads": 0,
        },
    }


def _safe_output(project_root: Path, output: Path) -> Path:
    root = (project_root.resolve() / "outputs" / "g8").resolve()
    target = output.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("output_must_stay_inside_outputs_g8") from exc
    return target


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("outputs/g8/preflight.json"))
    parser.add_argument("--skip-startup-check", action="store_true")
    parser.add_argument("--startup-timeout-seconds", type=float, default=180.0)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = _safe_output(root, root / args.output if not args.output.is_absolute() else args.output)
    result = collect_preflight(
        root,
        run_startup_check=not args.skip_startup_check,
        startup_timeout_seconds=args.startup_timeout_seconds,
    )
    _atomic_write_json(output, result)
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
