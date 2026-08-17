#!/usr/bin/env python3
"""Record a two-step G8 reboot and user-service recovery check.

``prepare`` records only stable pre-reboot facts.  A person then reboots the
board.  ``verify`` requires a changed kernel boot ID, an enabled and active
user service, and a healthy loopback runtime.  This tool never invokes reboot,
sudo, loginctl or another privilege-changing command.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


CONTRACT_VERSION = "g8-restart-result-1.0.0"
SERVICE_NAME = "cosmetic-g8.service"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_boot_id(path: Path = Path("/proc/sys/kernel/random/boot_id")) -> str:
    value = path.read_text(encoding="ascii").strip().lower()
    parts = value.split("-")
    if len(parts) != 5 or [len(part) for part in parts] != [8, 4, 4, 4, 12]:
        raise ValueError("boot_id_invalid")
    try:
        int("".join(parts), 16)
    except ValueError as exc:
        raise ValueError("boot_id_invalid") from exc
    return value


def _boot_id_sha256(value: str) -> str:
    """Store proof that a boot changed without retaining the kernel boot UUID."""

    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _run_command(command: Sequence[str], timeout_seconds: float = 10.0) -> tuple[int, str]:
    try:
        result = subprocess.run(
            list(command),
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
    return int(result.returncode), result.stdout.strip()


def service_state(
    runner: Callable[[Sequence[str], float], tuple[int, str]] = _run_command,
) -> dict[str, bool]:
    enabled_code, enabled_text = runner(
        ["systemctl", "--user", "is-enabled", SERVICE_NAME], 10.0
    )
    active_code, active_text = runner(
        ["systemctl", "--user", "is-active", SERVICE_NAME], 10.0
    )
    linger_code, linger_text = runner(
        [
            "loginctl",
            "show-user",
            str(os.getuid()) if hasattr(os, "getuid") else "0",
            "--property=Linger",
            "--value",
        ],
        10.0,
    )
    return {
        "enabled": enabled_code == 0 and enabled_text == "enabled",
        "active": active_code == 0 and active_text == "active",
        "linger_enabled": linger_code == 0 and linger_text == "yes",
    }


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


def runtime_ready(
    health_url: str,
    *,
    opener: Callable[..., Any] = urlopen,
    timeout_seconds: float = 3.0,
) -> bool:
    request = Request(health_url, method="GET", headers={"Accept": "application/json"})
    try:
        with opener(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    return bool(isinstance(payload, Mapping) and payload.get("runtime_ready") is True)


def wait_runtime_ready(
    health_url: str,
    *,
    timeout_seconds: float = 60.0,
    poll_seconds: float = 0.5,
    ready_probe: Callable[[str], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    probe = ready_probe or (lambda url: runtime_ready(url))
    started = clock()
    deadline = started + timeout_seconds
    polls = 0
    while True:
        polls += 1
        if probe(health_url):
            return {
                "ready": True,
                "elapsed_ms": round(max(0.0, clock() - started) * 1000.0, 3),
                "poll_count": polls,
            }
        remaining = deadline - clock()
        if remaining <= 0:
            return {
                "ready": False,
                "elapsed_ms": round(max(0.0, clock() - started) * 1000.0, 3),
                "poll_count": polls,
            }
        sleeper(min(poll_seconds, remaining))


def prepare_reboot(
    project_root: Path,
    *,
    boot_id_reader: Callable[[], str] = read_boot_id,
    state_reader: Callable[[], dict[str, bool]] = service_state,
) -> dict[str, Any]:
    state = state_reader()
    return {
        "contract_version": CONTRACT_VERSION,
        "prepared_at": _utc_now(),
        "verified_at": None,
        "boot_id_before_sha256": _boot_id_sha256(boot_id_reader()),
        "boot_id_after_sha256": None,
        "boot_id_changed": None,
        "systemd_enabled": bool(state.get("enabled")),
        "linger_enabled": bool(state.get("linger_enabled")),
        "reboot_completed": None,
        "service_active_after_reboot": None,
        "health_ready_after_reboot": None,
        "ready_seconds": None,
    }


def verify_reboot(
    project_root: Path,
    prepared: Mapping[str, Any],
    *,
    base_url: str = "http://127.0.0.1:5000",
    ready_timeout_seconds: float = 60.0,
    boot_id_reader: Callable[[], str] = read_boot_id,
    state_reader: Callable[[], dict[str, bool]] = service_state,
    ready_waiter: Callable[..., dict[str, Any]] = wait_runtime_ready,
) -> dict[str, Any]:
    if prepared.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("prepared_contract_invalid")
    before_hash = prepared.get("boot_id_before_sha256")
    if not isinstance(before_hash, str) or len(before_hash) != 64:
        raise ValueError("prepared_boot_id_missing")
    current_hash = _boot_id_sha256(boot_id_reader())
    changed = current_hash != before_hash
    health = ready_waiter(
        _health_url(base_url), timeout_seconds=ready_timeout_seconds
    )
    # Sample service state after the health wait so a normally activating user
    # unit is not misreported as inactive merely because verification was fast.
    state = state_reader()
    elapsed_ms = health.get("elapsed_ms")
    ready_seconds = (
        round(max(float(elapsed_ms) / 1000.0, 0.001), 3)
        if health.get("ready") is True and isinstance(elapsed_ms, (int, float))
        else None
    )
    return {
        "contract_version": CONTRACT_VERSION,
        "prepared_at": prepared.get("prepared_at"),
        "verified_at": _utc_now(),
        "boot_id_before_sha256": before_hash,
        "boot_id_after_sha256": current_hash,
        "boot_id_changed": changed,
        "systemd_enabled": bool(state.get("enabled")),
        "linger_enabled": bool(state.get("linger_enabled")),
        "reboot_completed": changed,
        "service_active_after_reboot": bool(state.get("active")),
        "health_ready_after_reboot": bool(health.get("ready")),
        "ready_seconds": ready_seconds,
    }


def _restart_passed(value: Mapping[str, Any]) -> bool:
    return bool(
        value.get("boot_id_changed") is True
        and value.get("systemd_enabled") is True
        and value.get("reboot_completed") is True
        and value.get("service_active_after_reboot") is True
        and value.get("health_ready_after_reboot") is True
        and isinstance(value.get("ready_seconds"), (int, float))
        and float(value["ready_seconds"]) > 0
    )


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
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "verify"):
        child = subparsers.add_parser(action)
        child.add_argument("--project-root", type=Path, default=Path.cwd())
        child.add_argument("--output", type=Path, default=Path("outputs/g8/g8_restart.json"))
    verify_parser = subparsers.choices["verify"]
    verify_parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    verify_parser.add_argument("--ready-timeout-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if getattr(args, "ready_timeout_seconds", 60.0) < 0.1:
        parser.error("--ready-timeout-seconds must be positive")
    root = args.project_root.resolve()
    output = _safe_output(root, root / args.output if not args.output.is_absolute() else args.output)
    if args.action == "prepare":
        result = prepare_reboot(root)
    else:
        if not output.is_file():
            raise SystemExit("prepared reboot file is missing")
        prepared = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(prepared, Mapping):
            raise SystemExit("prepared reboot file is invalid")
        result = verify_reboot(
            root,
            prepared,
            base_url=args.base_url,
            ready_timeout_seconds=args.ready_timeout_seconds,
        )
    _atomic_write_json(output, result)
    if args.action == "prepare":
        prepared_ok = result["systemd_enabled"] is True
        print(json.dumps({"status": "prepared" if prepared_ok else "fail"}, sort_keys=True))
        if not prepared_ok:
            raise SystemExit(1)
        print("사람이 직접 보드를 재부팅한 뒤 같은 파일로 verify를 실행하세요.")
    else:
        passed = _restart_passed(result)
        print(json.dumps({"status": "pass" if passed else "fail"}, sort_keys=True))
        if not passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
