"""FACE BEAT TensorRT 준비 상태를 출력하는 비파괴 진단 도구."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def command(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main() -> int:
    report: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "l4t": Path("/etc/nv_tegra_release").read_text(errors="replace").strip()
        if Path("/etc/nv_tegra_release").exists()
        else None,
        "jetpack": command("dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"),
        "cuda_compiler": command("nvcc", "--version"),
    }
    cuda_ready = False
    try:
        import torch

        cuda_ready = bool(torch.cuda.is_available())
        report.update(
            {
                "torch": torch.__version__,
                "torch_cuda_build": torch.version.cuda,
                "cuda_available": cuda_ready,
                "cuda_device_count": torch.cuda.device_count(),
                "cudnn": torch.backends.cudnn.version(),
                "gpu_name": torch.cuda.get_device_name(0) if cuda_ready else None,
            }
        )
    except Exception as exception:
        report["torch_error"] = str(exception)

    try:
        import torchvision

        report["torchvision"] = torchvision.__version__
    except Exception as exception:
        report["torchvision_error"] = str(exception)

    try:
        import tensorrt

        report["tensorrt"] = tensorrt.__version__
    except Exception as exception:
        report["tensorrt_error"] = str(exception)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not cuda_ready:
        print(
            "\n[FAIL] 현재 Python의 PyTorch가 CUDA를 사용할 수 없습니다.\n"
            "JetPack 버전에 맞는 NVIDIA PyTorch/torchvision을 설치한 뒤 다시 실행하세요.\n"
            "일반 PyPI CPU torch를 설치하면 TensorRT .engine 변환을 할 수 없습니다.",
            file=sys.stderr,
        )
        return 2
    if "torchvision" not in report:
        print("\n[FAIL] torchvision이 없거나 현재 PyTorch와 호환되지 않습니다.", file=sys.stderr)
        return 4
    if "tensorrt" not in report:
        print("\n[FAIL] TensorRT Python 모듈이 없습니다. JetPack TensorRT 패키지를 확인하세요.", file=sys.stderr)
        return 3
    print("\n[OK] CUDA PyTorch와 TensorRT를 사용할 수 있습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
