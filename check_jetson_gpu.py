from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def command(*args):
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def main():
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "l4t": (
            Path("/etc/nv_tegra_release").read_text(errors="replace").strip()
            if Path("/etc/nv_tegra_release").exists()
            else None
        ),
        "cuda_compiler": command("nvcc", "--version"),
    }

    ok = True

    try:
        import tensorrt as trt
        report["tensorrt"] = trt.__version__
    except Exception as e:
        report["tensorrt_error"] = str(e)
        ok = False

    try:
        import pycuda.driver as cuda
        import pycuda.autoinit

        report["cuda_driver"] = cuda.get_driver_version()
        report["gpu_name"] = cuda.Device(0).name()
        report["gpu_memory_mb"] = cuda.Device(0).total_memory() // 1024 // 1024
    except Exception as e:
        report["pycuda_error"] = str(e)
        ok = False

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if ok:
        print("\n[OK] Jetson CUDA + TensorRT + PyCUDA 사용 가능")
        return 0

    print("\n[FAIL] TensorRT 또는 CUDA 환경을 확인하세요.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
