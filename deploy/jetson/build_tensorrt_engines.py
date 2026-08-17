#!/usr/bin/env python3
"""Build two FP16 engines on the target Jetson and verify local receipts."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import yaml
from cosmetic.common.io import atomic_write_json
from cosmetic.runtime.trt_models import verify_engine_parity

POLICY_VERSION = "tensorrt-build-policy-1.0.0"
RECEIPT_VERSION = "tensorrt-engine-receipt-1.0.0"
BUILD_MODELS = ("facebeat", "dry_oily")

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _inside(root: Path, relative: str, *, must_exist: bool) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("artifact_path_outside_project")
    if must_exist and not path.is_file():
        raise FileNotFoundError(relative)
    return path

def load_policy(root: Path, path: Path | None = None) -> dict[str, Any]:
    target = path or root / "config" / "tensorrt_build.yaml"
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("contract_version") != POLICY_VERSION:
        raise ValueError("unsupported_tensorrt_build_policy")
    models = value.get("models")
    if not isinstance(models, dict) or set(models) != {"acne", *BUILD_MODELS}:
        raise ValueError("model_policy_set_invalid")
    return value

def _verify_hash(root: Path, relative: str, expected: str) -> Path:
    path = _inside(root, relative, must_exist=True)
    if _sha256(path) != expected:
        raise ValueError(f"sha256_mismatch:{relative}")
    return path

def source_checks(root: Path, model: Mapping[str, Any]) -> None:
    if model.get("action") == "verify_existing":
        _verify_hash(root, str(model["engine"]), str(model["engine_sha256"]))
        return
    _verify_hash(root, str(model["onnx"]), str(model["onnx_sha256"]))
    _verify_hash(root, str(model["metadata"]), str(model["metadata_sha256"]))

def build_command(policy: Mapping[str, Any], model: Mapping[str, Any], output: str) -> list[str]:
    trtexec = str(policy["target"]["trtexec"])
    name = str(model["input_name"])
    profile = model["profile"]
    command = [
        trtexec,
        f"--onnx={model['onnx']}",
        f"--saveEngine={output}",
        "--fp16",
        "--skipInference",
        "--profilingVerbosity=detailed",
    ]
    if model.get("static_input") is True:
        # TensorRT derives a static ONNX input shape from the network. Passing
        # --shapes for that model is rejected by trtexec 10.3.
        pass
    elif profile["min"] == profile["opt"] == profile["max"]:
        command.append(f"--shapes={name}:{profile['opt']}")
    else:
        command.extend([
            f"--minShapes={name}:{profile['min']}",
            f"--optShapes={name}:{profile['opt']}",
            f"--maxShapes={name}:{profile['max']}",
        ])
    return command

def warmup_commands(policy: Mapping[str, Any], model: Mapping[str, Any], engine: str) -> list[list[str]]:
    if model.get("static_input") is True:
        shapes: list[str | None] = [None]
    elif "warmup_shape" in model:
        shapes = [model["warmup_shape"]]
    else:
        profile = model["profile"]
        shapes = list(dict.fromkeys((profile["min"], profile["max"])))
    commands = []
    for shape in shapes:
        command = [
            str(policy["target"]["trtexec"]),
            f"--loadEngine={engine}",
            "--warmUp=0",
            "--duration=0",
            "--iterations=1",
        ]
        if shape is not None:
            command.insert(2, f"--shapes={model['input_name']}:{shape}")
        commands.append(command)
    return commands

def _checked(command: list[str], *, cwd: Path) -> None:
    result = subprocess.run(
        list(command), cwd=cwd, check=False, capture_output=True, text=True, errors="replace"
    )
    if result.returncode != 0:
        lines = (result.stdout + "\n" + result.stderr).splitlines()[-20:]
        raise RuntimeError("trtexec_failed\n" + "\n".join(lines))

def observe_target(policy: Mapping[str, Any]) -> dict[str, str]:
    target = policy["target"]
    trtexec = Path(str(target["trtexec"]))
    parser_library = Path(str(target["onnx_parser_library"]))
    if platform.machine() != target["architecture"] or not trtexec.is_file() or not parser_library.is_file():
        raise RuntimeError("build_requires_target_jetson")
    model_path = Path("/proc/device-tree/model")
    l4t_path = Path("/etc/nv_tegra_release")
    cuda_path = Path("/usr/local/cuda/version.json")
    model = model_path.read_bytes().replace(b"\x00", b"").decode(errors="replace")
    l4t = l4t_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    cuda_data = json.loads(cuda_path.read_text(encoding="utf-8"))
    cuda_version = str(cuda_data.get("cuda", {}).get("version", ""))
    version_result = subprocess.run(
        [str(trtexec), "--help"], check=False, capture_output=True, text=True, errors="replace"
    )
    version_text = (version_result.stdout + "\n" + version_result.stderr).strip()
    banner = next((line.strip() for line in version_text.splitlines() if "TensorRT v" in line), "")
    expected = (
        (str(target["model_contains"]), model),
        (str(target["l4t_contains"]), l4t),
        (str(target["cuda_version_prefix"]), cuda_version),
        (str(target["tensorrt_version_contains"]), banner),
    )
    if version_result.returncode != 0 or any(token not in actual for token, actual in expected):
        raise RuntimeError("target_environment_mismatch")
    return {
        "architecture": platform.machine(),
        "device_model": model.strip(),
        "l4t": l4t.strip(),
        "cuda": cuda_version,
        "trtexec_banner": banner[:240],
        "onnx_parser_library": parser_library.name,
        "expected_compute_capability": str(target["gpu_compute_capability"]),
    }

def _write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"receipt_exists:{path}")
    atomic_write_json(path, receipt)
def _bundle_source(root: Path) -> str:
    manifest = json.loads((root / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    source_commit = manifest.get("source_commit")
    if not isinstance(source_commit, str) or len(source_commit) != 40 or any(
        value not in "0123456789abcdefABCDEF" for value in source_commit
    ):
        raise ValueError("bundle_source_commit_invalid")
    return source_commit
def _receipt_base(name: str, observed: Mapping[str, str], engine: Path, root: Path, source_commit: str) -> dict[str, Any]:
    return {
        "contract_version": RECEIPT_VERSION,
        "model_id": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bundle_source_commit": source_commit,
        "observed_target": dict(observed),
        "engine": {
            "path": engine.relative_to(root).as_posix(),
            "size_bytes": engine.stat().st_size,
            "sha256": _sha256(engine),
        },
        "load_and_warmup": "pass",
    }
def build(root: Path, policy: Mapping[str, Any], name: str) -> Path:
    if name not in BUILD_MODELS:
        raise ValueError("only_facebeat_or_dry_oily_can_be_built")
    model = policy["models"][name]
    source_commit = _bundle_source(root)
    source_checks(root, model)
    observed = observe_target(policy)
    engine = _inside(root, str(model["engine"]), must_exist=False)
    receipt_path = _inside(root, str(model["receipt"]), must_exist=False)
    if engine.exists() or receipt_path.exists():
        raise FileExistsError("engine_or_receipt_already_exists")
    engine.parent.mkdir(parents=True, exist_ok=True)
    temporary = engine.with_suffix(engine.suffix + ".building")
    if temporary.exists():
        raise FileExistsError(f"unfinished_engine_exists:{temporary}")
    command = build_command(policy, model, temporary.relative_to(root).as_posix())
    _checked(command, cwd=root)
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError("trtexec_did_not_create_engine")
    warmups = warmup_commands(policy, model, temporary.relative_to(root).as_posix())
    for warmup in warmups:
        _checked(warmup, cwd=root)
    parity = verify_engine_parity(
        name,
        temporary,
        _inside(root, str(model["metadata"]), must_exist=True),
        atol=float(model["fp16_atol"]),
        rtol=float(model["fp16_rtol"]),
    )
    temporary.replace(engine)
    receipt = _receipt_base(name, observed, engine, root, source_commit)
    receipt.update(
        {
            "status": "built_and_parity_verified",
            "activation_ready": True,
            "source": {
                "onnx": model["onnx"],
                "onnx_sha256": model["onnx_sha256"],
                "metadata": model["metadata"],
                "metadata_sha256": model["metadata_sha256"],
            },
            "precision": "FP16",
            "profile": dict(model["profile"]),
            "build_command": command,
            "warmup_commands": warmups,
            "parity": parity,
        }
    )
    _write_receipt(receipt_path, receipt)
    return receipt_path
def verify_acne(root: Path, policy: Mapping[str, Any]) -> Path:
    model = policy["models"]["acne"]
    source_commit = _bundle_source(root)
    source_checks(root, model)
    observed = observe_target(policy)
    engine = _inside(root, str(model["engine"]), must_exist=True)
    commands = warmup_commands(policy, model, str(model["engine"]))
    for command in commands:
        _checked(command, cwd=root)
    receipt = _receipt_base("acne", observed, engine, root, source_commit)
    receipt.update(
        {
            "status": "approved_existing_engine_verified",
            "activation_ready": True,
            "warmup_commands": commands,
            "parity": {"status": "not_repeated", "basis": "approved_existing_engine"},
        }
    )
    receipt_path = _inside(root, str(model["receipt"]), must_exist=False)
    _write_receipt(receipt_path, receipt)
    return receipt_path
def receipt_status(root: Path, policy: Mapping[str, Any], name: str, observed: Mapping[str, str] | None = None) -> dict[str, Any]:
    model = policy["models"][name]
    source_checks(root, model)
    current_target = observed or observe_target(policy)
    receipt_path = _inside(root, str(model["receipt"]), must_exist=True)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    engine = _inside(root, str(receipt.get("engine", {}).get("path", "")), must_exist=True)
    valid = bool(
        receipt.get("contract_version") == RECEIPT_VERSION
        and receipt.get("model_id") == name
        and receipt.get("bundle_source_commit") == _bundle_source(root)
        and receipt.get("observed_target") == current_target
        and receipt.get("engine", {}).get("path") == model["engine"]
        and receipt.get("engine", {}).get("sha256") == _sha256(engine)
        and receipt.get("engine", {}).get("size_bytes") == engine.stat().st_size
    )
    if model["action"] == "verify_existing":
        valid = valid and receipt.get("engine", {}).get("sha256") == model["engine_sha256"]
    else:
        source = receipt.get("source", {})
        valid = valid and source.get("onnx_sha256") == model["onnx_sha256"]
        valid = valid and source.get("metadata_sha256") == model["metadata_sha256"]
        valid = valid and receipt.get("profile") == model["profile"]
    ready = valid and receipt.get("activation_ready") is True
    if model["action"] == "build_fp16":
        ready = ready and receipt.get("parity", {}).get("status") == "pass"
    return {"model_id": name, "receipt_valid": valid, "activation_ready": ready}
def preflight_status(root: Path, policy: Mapping[str, Any], name: str) -> dict[str, Any]:
    try:
        return receipt_status(root, policy, name)
    except (FileNotFoundError, OSError, ValueError, TypeError, json.JSONDecodeError):
        return {"model_id": name, "receipt_valid": False, "activation_ready": False}
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "build", "verify-acne", "preflight"))
    parser.add_argument("--model", choices=BUILD_MODELS)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    policy = load_policy(root)
    if args.command in {"plan", "build"} and args.model is None:
        parser.error("--model is required")
    if args.command == "plan":
        model = policy["models"][args.model]
        source_checks(root, model)
        result: Any = {"model_id": args.model, "command": build_command(policy, model, model["engine"])}
    elif args.command == "build":
        result = {"receipt": str(build(root, policy, args.model).relative_to(root)), "activation_ready": True}
    elif args.command == "verify-acne":
        result = {"receipt": str(verify_acne(root, policy).relative_to(root)), "activation_ready": True}
    else:
        names = ("acne", *BUILD_MODELS)
        statuses = [preflight_status(root, policy, name) for name in names]
        result = {"models": statuses, "ready": all(item["activation_ready"] for item in statuses)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "preflight" and not result["ready"]:
        raise SystemExit(1)
if __name__ == "__main__":
    main()
