"""Small TensorRT 10 runner using CUDA Runtime API buffers."""

from __future__ import annotations

import ctypes
import time
from pathlib import Path
from threading import Lock

import numpy as np


def cuda_device_count() -> int:
    """Return the CUDA Runtime device count without importing PyTorch."""

    try:
        library = ctypes.CDLL("libcudart.so")
    except OSError:
        return 0
    library.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    library.cudaGetDeviceCount.restype = ctypes.c_int
    count = ctypes.c_int()
    return count.value if library.cudaGetDeviceCount(ctypes.byref(count)) == 0 else 0


class _CudaRuntime:
    """Expose only the CUDA calls needed for one synchronous inference."""

    def __init__(self, device: int) -> None:
        self.library = ctypes.CDLL("libcudart.so")
        self.device = device
        self.library.cudaSetDevice.argtypes = [ctypes.c_int]
        self.library.cudaSetDevice.restype = ctypes.c_int
        self.library.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.library.cudaStreamCreate.restype = ctypes.c_int
        self.library.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.library.cudaStreamDestroy.restype = ctypes.c_int
        self.library.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.library.cudaMalloc.restype = ctypes.c_int
        self.library.cudaFree.argtypes = [ctypes.c_void_p]
        self.library.cudaFree.restype = ctypes.c_int
        self.library.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.library.cudaMemcpyAsync.restype = ctypes.c_int
        self.library.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.library.cudaStreamSynchronize.restype = ctypes.c_int
        self.select_device()
        self.stream = ctypes.c_void_p()
        self._check(self.library.cudaStreamCreate(ctypes.byref(self.stream)), "stream create")

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA {operation} failed with code {code}")

    def select_device(self) -> None:
        self._check(self.library.cudaSetDevice(self.device), "device selection")

    def allocate(self, size: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        self._check(self.library.cudaMalloc(ctypes.byref(pointer), size), "allocation")
        return pointer

    def copy_to_device(self, device: ctypes.c_void_p, host: np.ndarray) -> None:
        self._check(
            self.library.cudaMemcpyAsync(
                device,
                ctypes.c_void_p(host.ctypes.data),
                host.nbytes,
                1,
                self.stream,
            ),
            "host-to-device copy",
        )

    def copy_to_host(self, host: np.ndarray, device: ctypes.c_void_p) -> None:
        self._check(
            self.library.cudaMemcpyAsync(
                ctypes.c_void_p(host.ctypes.data),
                device,
                host.nbytes,
                2,
                self.stream,
            ),
            "device-to-host copy",
        )

    def synchronize(self) -> None:
        self._check(self.library.cudaStreamSynchronize(self.stream), "stream sync")

    def free(self, pointer: ctypes.c_void_p) -> None:
        self._check(self.library.cudaFree(pointer), "free")

    def close(self) -> None:
        if self.stream:
            self._check(self.library.cudaStreamDestroy(self.stream), "stream destroy")
            self.stream = ctypes.c_void_p()


class TensorRTRunner:
    """Deserialize one engine and return named NumPy outputs."""

    def __init__(
        self,
        engine_path: Path,
        *,
        input_name: str,
        output_names: tuple[str, ...],
        device: int = 0,
    ) -> None:
        import tensorrt as trt

        self.trt = trt
        self.input_name = input_name
        self.output_names = output_names
        self._lock = Lock()
        self.cuda = _CudaRuntime(device)
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError("TensorRT engine could not be deserialized")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT execution context could not be created")
        names = {
            self.engine.get_tensor_name(index)
            for index in range(self.engine.num_io_tensors)
        }
        expected = {input_name, *output_names}
        if names != expected:
            raise RuntimeError("TensorRT I/O names differ from the approved contract")

    def infer(self, value: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
        """Copy one contiguous batch to the engine and copy all outputs back."""

        with self._lock:
            self.cuda.select_device()
            input_dtype = self.trt.nptype(self.engine.get_tensor_dtype(self.input_name))
            batch = np.ascontiguousarray(value, dtype=input_dtype)
            if self.context.set_input_shape(self.input_name, tuple(batch.shape)) is False:
                raise RuntimeError("TensorRT rejected the input shape")
            host_outputs: dict[str, np.ndarray] = {}
            device_buffers: list[ctypes.c_void_p] = []
            try:
                input_buffer = self.cuda.allocate(batch.nbytes)
                device_buffers.append(input_buffer)
                self.context.set_tensor_address(self.input_name, int(input_buffer.value or 0))
                self.cuda.copy_to_device(input_buffer, batch)
                for name in self.output_names:
                    shape = tuple(self.context.get_tensor_shape(name))
                    if any(dimension < 0 for dimension in shape):
                        raise RuntimeError("TensorRT output shape is unresolved")
                    dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
                    output = np.empty(shape, dtype=dtype)
                    buffer = self.cuda.allocate(output.nbytes)
                    device_buffers.append(buffer)
                    host_outputs[name] = output
                    self.context.set_tensor_address(name, int(buffer.value or 0))
                started = time.perf_counter()
                if not self.context.execute_async_v3(stream_handle=int(self.cuda.stream.value or 0)):
                    raise RuntimeError("TensorRT inference failed")
                for name, buffer in zip(self.output_names, device_buffers[1:], strict=True):
                    self.cuda.copy_to_host(host_outputs[name], buffer)
                self.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return host_outputs, elapsed_ms
            finally:
                for buffer in reversed(device_buffers):
                    self.cuda.free(buffer)

    def close(self) -> None:
        self.cuda.close()

