from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy" / "jetson" / "build_tensorrt_engines.py"
SPEC = importlib.util.spec_from_file_location("build_tensorrt_engines", SCRIPT)
assert SPEC and SPEC.loader
build_assets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_assets)
SOURCE_COMMIT = "a" * 40


def _write_manifest(root: Path) -> None:
    (root / "BUNDLE_MANIFEST.json").write_text(
        json.dumps({"source_commit": SOURCE_COMMIT}), encoding="utf-8"
    )


def test_policy_pins_exact_portable_sources_and_profiles() -> None:
    policy = build_assets.load_policy(ROOT)
    facebeat = policy["models"]["facebeat"]
    dry_oily = policy["models"]["dry_oily"]

    build_assets.source_checks(ROOT, facebeat)
    build_assets.source_checks(ROOT, dry_oily)
    assert facebeat["profile"] == {
        "min": "1x3x224x224",
        "opt": "1x3x224x224",
        "max": "1x3x224x224",
    }
    assert facebeat["static_input"] is True
    assert dry_oily["profile"] == {
        "min": "1x3x224x224",
        "opt": "5x3x224x224",
        "max": "5x3x224x224",
    }


def test_plan_omits_shape_for_static_facebeat_and_profiles_dynamic_dry_oily() -> None:
    policy = build_assets.load_policy(ROOT)
    face = build_assets.build_command(policy, policy["models"]["facebeat"], "face.engine")
    dry = build_assets.build_command(policy, policy["models"]["dry_oily"], "dry.engine")

    assert not any(item.startswith("--shapes") for item in face)
    assert not any(item.startswith("--minShapes") for item in face)
    assert "--minShapes=images:1x3x224x224" in dry
    assert "--optShapes=images:5x3x224x224" in dry
    assert "--maxShapes=images:5x3x224x224" in dry
    assert "--fp16" in face and "--fp16" in dry
    assert "--skipInference" in face and "--skipInference" in dry

    face_warmups = build_assets.warmup_commands(policy, policy["models"]["facebeat"], "face.engine")
    dry_warmups = build_assets.warmup_commands(policy, policy["models"]["dry_oily"], "dry.engine")
    assert len(face_warmups) == 1
    assert not any(item.startswith("--shapes") for item in face_warmups[0])
    assert [command[2] for command in dry_warmups] == [
        "--shapes=images:1x3x224x224",
        "--shapes=images:5x3x224x224",
    ]


def test_generated_receipt_is_valid_but_not_active_before_parity(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    policy = build_assets.load_policy(ROOT)
    model = dict(policy["models"]["facebeat"])
    model.update(
        {
            "onnx": "source.onnx",
            "metadata": "source.metadata.json",
            "engine": "outputs/tensorrt/engines/model.engine",
            "receipt": "outputs/tensorrt/receipts/model.json",
        }
    )
    (tmp_path / "source.onnx").write_bytes(b"onnx")
    (tmp_path / "source.metadata.json").write_text("{}", encoding="utf-8")
    model["onnx_sha256"] = build_assets._sha256(tmp_path / "source.onnx")
    model["metadata_sha256"] = build_assets._sha256(tmp_path / "source.metadata.json")
    engine = tmp_path / model["engine"]
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"engine")
    receipt = {
        "contract_version": build_assets.RECEIPT_VERSION,
        "model_id": "facebeat",
        "bundle_source_commit": SOURCE_COMMIT,
        "observed_target": {"device": "test"},
        "engine": {
            "path": model["engine"],
            "size_bytes": engine.stat().st_size,
            "sha256": build_assets._sha256(engine),
        },
        "source": {
            "onnx_sha256": model["onnx_sha256"],
            "metadata_sha256": model["metadata_sha256"],
        },
        "profile": model["profile"],
        "activation_ready": False,
        "parity": {"status": "pending", "activation_blocked": True},
    }
    receipt_path = tmp_path / model["receipt"]
    receipt_path.parent.mkdir(parents=True)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    local_policy = {**policy, "models": {**policy["models"], "facebeat": model}}

    status = build_assets.receipt_status(
        tmp_path, local_policy, "facebeat", {"device": "test"}
    )
    assert status == {
        "model_id": "facebeat",
        "receipt_valid": True,
        "activation_ready": False,
    }
    assert not build_assets.receipt_status(
        tmp_path, local_policy, "facebeat", {"device": "another"}
    )["receipt_valid"]


def test_receipt_rejects_engine_tampering(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    policy = build_assets.load_policy(ROOT)
    model = dict(policy["models"]["facebeat"])
    model.update({"onnx": "source", "metadata": "metadata", "engine": "engine", "receipt": "receipt"})
    for relative, payload in (("source", b"o"), ("metadata", b"m"), ("engine", b"e")):
        (tmp_path / relative).write_bytes(payload)
    model["onnx_sha256"] = build_assets._sha256(tmp_path / "source")
    model["metadata_sha256"] = build_assets._sha256(tmp_path / "metadata")
    receipt = {
        "contract_version": build_assets.RECEIPT_VERSION,
        "model_id": "facebeat",
        "bundle_source_commit": SOURCE_COMMIT,
        "observed_target": {"device": "test"},
        "engine": {"path": "engine", "size_bytes": 1, "sha256": "0" * 64},
        "source": {"onnx_sha256": model["onnx_sha256"], "metadata_sha256": model["metadata_sha256"]},
        "profile": model["profile"],
        "activation_ready": True,
        "parity": {"status": "pass"},
    }
    (tmp_path / "receipt").write_text(json.dumps(receipt), encoding="utf-8")
    local_policy = {**policy, "models": {**policy["models"], "facebeat": model}}

    status = build_assets.receipt_status(
        tmp_path, local_policy, "facebeat", {"device": "test"}
    )
    assert status["receipt_valid"] is False


def test_build_refuses_acne_regeneration() -> None:
    policy = build_assets.load_policy(ROOT)
    with pytest.raises(ValueError, match="only_facebeat_or_dry_oily"):
        build_assets.build(ROOT, policy, "acne")
