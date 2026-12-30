"""TensorRT 10, batch one. No ORT, PyTorch or CUDA Python dependency on JetPack."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .trt_pack import OUTPUTS, OUTPUT_SHAPES, SPECS, filename, verify_pack


def fp16_layers(info):
    """Count compute layers with half inputs AND outputs, never copies or casts."""
    def half(tensors):
        return any(re.search(r"\b(?:fp16|half|float16)\b", item.get("Format/Datatype", ""), re.I)
                   for item in tensors)

    layers = info["Layers"] if isinstance(info, dict) else info
    return sum(
        1 for layer in layers
        if isinstance(layer, dict)
        and layer.get("LayerType", "").lower() in {
            "convolution", "caskconvolution", "caskdeconvolution", "caskgemm", "caskgemmconvolution",
            "gemm", "matrixmultiply", "fullyconnected", "convolutionactivation",
        }
        and half(layer.get("Inputs", [])) and half(layer.get("Outputs", []))
    )


class Cuda:
    """Synchronous transfers for execute_v2. Each engine owns its own device buffers."""
    def __init__(self):
        ptr = ct.c_void_p
        lib = ct.CDLL("cudart64_12.dll" if os.name == "nt" else "libcudart.so.12")
        lib.cudaMalloc.argtypes = [ct.POINTER(ptr), ct.c_size_t]
        lib.cudaFree.argtypes = [ptr]
        lib.cudaMemcpy.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int]
        self.lib = lib

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA runtime error {status}")

    def alloc(self, size):
        ptr = ct.c_void_p()
        self.check(self.lib.cudaMalloc(ct.byref(ptr), size))
        return ptr.value

    def copy(self, dst, src, size, direction):
        self.check(self.lib.cudaMemcpy(dst, src, size, direction))


class Session:
    """Minimal inference interface shared with the CPU pipeline."""
    def __init__(self, trt, runtime, cuda, name, plan, sha):
        self.lock = threading.Lock()
        self.name = name
        self.runtime = runtime
        self.cuda = cuda
        self.ptrs = {}
        self.sha = sha
        self.key, self.shape, _ = SPECS[name]
        self.engine = engine = runtime.deserialize_cuda_engine(plan)
        if engine is None:
            raise RuntimeError(f"Rebuild {name} on this GPU")
        self.ctx = ctx = engine.create_execution_context()
        if ctx is None or not ctx.set_input_shape(self.key, self.shape):
            raise RuntimeError(f"Invalid TensorRT context: {name}")
        self.names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.outputs = [n for n in self.names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if set(self.outputs) != OUTPUTS[name] or set(self.names) - set(self.outputs) != {self.key}:
            raise ValueError(f"Engine I/O mismatch: {name}")
        self.shapes = {}
        for n in self.names:
            dims = tuple(ctx.get_tensor_shape(n))
            expected = self.shape if n == self.key else OUTPUT_SHAPES[name][n]
            if (dims != expected or engine.get_tensor_dtype(n) != trt.float32
                    or engine.get_tensor_format(n) != trt.TensorFormat.LINEAR
                    or engine.get_tensor_location(n) != trt.TensorLocation.DEVICE):
                raise ValueError(f"Unsupported I/O for {name}: {n} {dims}")
            self.shapes[n] = dims
            self.ptrs[n] = cuda.alloc(int(np.prod(dims)) * 4)
        inspector = engine.create_engine_inspector()
        inspector.execution_context = ctx
        info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        self.layers = fp16_layers(info)
        if not self.layers:
            raise RuntimeError(f"No inspected FP16 compute layers: {name}")
        self.runs = self.errors = 0
        self.run(None, {self.key: np.zeros(self.shape, np.float32)}, probe=True)

    def __del__(self):
        for ptr in getattr(self, "ptrs", {}).values():
            self.cuda.lib.cudaFree(ptr)

    def get_providers(self):
        return ["TensorRT"]

    def get_inputs(self):
        return [SimpleNamespace(name=self.key)]

    def run(self, outputs, feed, *, probe=False):
        with self.lock:
            try:
                raw_in = feed[self.key]
                if isinstance(raw_in, np.ndarray) and raw_in.dtype == np.float32 and raw_in.flags["C_CONTIGUOUS"]:
                    x = raw_in
                else:
                    x = np.ascontiguousarray(raw_in, dtype=np.float32)
                if x.shape != self.shape or not (np.isfinite(x.min()) and np.isfinite(x.max())):
                    raise ValueError(f"Invalid input: {self.name}")
                self.cuda.copy(self.ptrs[self.key], x.ctypes.data, x.nbytes, 1)
                if not self.ctx.execute_v2([self.ptrs[n] for n in self.names]):
                    raise RuntimeError(f"Inference failed: {self.name}")
                result = {}
                for key in self.outputs:
                    y = np.empty(self.shapes[key], np.float32)
                    self.cuda.copy(y.ctypes.data, self.ptrs[key], y.nbytes, 2)
                    if not (np.isfinite(y.min()) and np.isfinite(y.max())):
                        raise FloatingPointError(f"Nonfinite output: {self.name}/{key}")
                    result[key] = y
                values = [result[n] for n in (outputs or self.outputs)]
                if not probe:
                    self.runs += 1
                return values
            except Exception:
                self.errors += 1
                raise

    def evidence(self):
        return dict(fp16_layers=self.layers, successful_runs=self.runs,
                    errors=self.errors, engine_sha256=self.sha)


def load(onnx: Path, folder: Path):
    manifest = verify_pack(onnx, folder)
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    cuda = Cuda()
    sessions = {}
    for name in SPECS:
        path = folder / filename(name)
        sha = manifest["engines"][name]
        plan = path.read_bytes()
        if hashlib.sha256(plan).hexdigest() != sha:
            raise ValueError(f"Engine changed during startup: {name}")
        sessions[name] = Session(trt, runtime, cuda, name, plan, sha)
        sessions[name].logger = logger
        print(f"[TensorRT] {name}: {sessions[name].layers} FP16 compute layers, probe OK", flush=True)
    return sessions


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    load(models / "onnx", models / "trt")
    print("[OK] All four engines completed a finite startup probe. Live inputs still required.")
