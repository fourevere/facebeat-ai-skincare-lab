#!/usr/bin/env python3
"""Verify USB camera loss and recovery through the public health endpoint."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


CONTRACT_VERSION = "g8-camera-reconnect-1.0.0"
CAMERA_ERRORS = {
    "camera_not_started",
    "camera_open_failed",
    "camera_read_failed",
    "camera_stopped",
    "camera_stop_timeout",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _source_commit(project_root: Path) -> str:
    value = json.loads(
        (project_root.resolve() / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8")
    )
    commit = value.get("source_commit") if isinstance(value, Mapping) else None
    if not isinstance(commit, str) or len(commit) != 40:
        raise ValueError("bundle_source_commit_invalid")
    try:
        int(commit, 16)
    except ValueError as exc:
        raise ValueError("bundle_source_commit_invalid") from exc
    return commit.lower()


def _health_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("base_url_must_be_loopback_http")
    port = parsed.port or 80
    host = f"[{parsed.hostname}]" if parsed.hostname == "::1" else parsed.hostname
    return f"http://{host}:{port}/api/health"


def read_health(
    health_url: str,
    *,
    opener: Callable[..., Any] = urlopen,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Return allowlisted health facts; never retain an HTTP error body."""

    request = Request(health_url, method="GET", headers={"Accept": "application/json"})
    status_code = 0
    try:
        with opener(request, timeout=timeout_seconds) as response:
            status_code = int(getattr(response, "status", 200))
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        status_code = int(exc.code)
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            payload = None
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError):
        payload = None
    components = payload.get("components") if isinstance(payload, Mapping) else None
    camera = components.get("camera") if isinstance(components, Mapping) else None
    error = camera.get("error") if isinstance(camera, Mapping) else None
    safe_error = error if isinstance(error, str) and error in CAMERA_ERRORS else None
    return {
        "http_status": status_code,
        "runtime_ready": bool(isinstance(payload, Mapping) and payload.get("runtime_ready") is True),
        "camera_opened": bool(isinstance(camera, Mapping) and camera.get("opened") is True),
        "camera_fresh": bool(isinstance(camera, Mapping) and camera.get("has_fresh_frame") is True),
        "camera_error": safe_error,
    }


def wait_for_health_state(
    health_url: str,
    *,
    desired_ready: bool,
    timeout_seconds: float,
    poll_seconds: float = 0.25,
    health_reader: Callable[[str], dict[str, Any]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    reader = health_reader or (lambda url: read_health(url))
    started = clock()
    deadline = started + timeout_seconds
    polls = 0
    latest: dict[str, Any] = {
        "http_status": 0,
        "runtime_ready": False,
        "camera_opened": False,
        "camera_fresh": False,
        "camera_error": None,
    }
    while True:
        latest = reader(health_url)
        polls += 1
        ready = latest.get("runtime_ready") is True
        if ready is desired_ready:
            return {
                "observed": True,
                "elapsed_ms": round(max(0.0, clock() - started) * 1000.0, 3),
                "poll_count": polls,
                **latest,
            }
        remaining = deadline - clock()
        if remaining <= 0:
            return {
                "observed": False,
                "elapsed_ms": round(max(0.0, clock() - started) * 1000.0, 3),
                "poll_count": polls,
                **latest,
            }
        sleeper(min(poll_seconds, remaining))


def run_reconnect_check(
    project_root: Path,
    *,
    base_url: str = "http://127.0.0.1:5000",
    initial_timeout_seconds: float = 30.0,
    disconnect_timeout_seconds: float = 20.0,
    reconnect_timeout_seconds: float = 40.0,
    interactive: bool = True,
    prompt: Callable[[str], str] = input,
    health_reader: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    source_commit = _source_commit(project_root)
    url = _health_url(base_url)
    initial = wait_for_health_state(
        url,
        desired_ready=True,
        timeout_seconds=initial_timeout_seconds,
        health_reader=health_reader,
    )
    disconnected: dict[str, Any] = {"observed": False, "elapsed_ms": 0.0, "poll_count": 0}
    reconnected: dict[str, Any] = {"observed": False, "elapsed_ms": 0.0, "poll_count": 0}
    failure_reasons: list[str] = []
    if not initial["observed"]:
        failure_reasons.append("initial_camera_not_ready")
    else:
        if interactive:
            prompt("USB 카메라를 분리한 뒤 Enter를 누르세요: ")
        disconnected = wait_for_health_state(
            url,
            desired_ready=False,
            timeout_seconds=disconnect_timeout_seconds,
            health_reader=health_reader,
        )
        if not disconnected["observed"]:
            failure_reasons.append("camera_disconnect_not_observed")
        else:
            if interactive:
                prompt("같은 USB 카메라를 다시 연결한 뒤 Enter를 누르세요: ")
            reconnected = wait_for_health_state(
                url,
                desired_ready=True,
                timeout_seconds=reconnect_timeout_seconds,
                health_reader=health_reader,
            )
            if not reconnected["observed"]:
                failure_reasons.append("camera_reconnect_failed")
    return {
        "contract_version": CONTRACT_VERSION,
        "created_at": _utc_now(),
        "source_commit": source_commit,
        "status": "pass" if not failure_reasons else "fail",
        "failure_reasons": failure_reasons,
        "initial_ready": initial,
        "disconnect": disconnected,
        "reconnect": reconnected,
        "privacy": {
            "stored_frames": 0,
            "stored_survey_responses": 0,
            "stored_analysis_ids": 0,
            "stored_raw_payloads": 0,
        },
    }


def _safe_output(project_root: Path, output: Path) -> Path:
    allowed = (project_root.resolve() / "outputs" / "g8").resolve()
    target = output.resolve()
    try:
        target.relative_to(allowed)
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
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--output", type=Path, default=Path("outputs/g8/camera_reconnect.json"))
    parser.add_argument("--initial-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--disconnect-timeout-seconds", type=float, default=20.0)
    parser.add_argument("--reconnect-timeout-seconds", type=float, default=40.0)
    parser.add_argument("--non-interactive", action="store_true")
    args = parser.parse_args()
    for value in (
        args.initial_timeout_seconds,
        args.disconnect_timeout_seconds,
        args.reconnect_timeout_seconds,
    ):
        if not 0.1 <= value <= 300.0:
            parser.error("timeouts must be between 0.1 and 300 seconds")
    root = args.project_root.resolve()
    output = _safe_output(root, root / args.output if not args.output.is_absolute() else args.output)
    result = run_reconnect_check(
        root,
        base_url=args.base_url,
        initial_timeout_seconds=args.initial_timeout_seconds,
        disconnect_timeout_seconds=args.disconnect_timeout_seconds,
        reconnect_timeout_seconds=args.reconnect_timeout_seconds,
        interactive=not args.non_interactive,
    )
    _atomic_write_json(output, result)
    print(json.dumps({"status": result["status"], "failure_reasons": result["failure_reasons"]}, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
