"""One-camera TensorRT 10 build. Only deserialize trusted, locally built plans."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

# Batch one matches both the camera pipeline and the serialized video worker.
SPECS = {
    "pose_672x384": ("images", (1, 3, 384, 672), 1024),
    "dyadgcn_lite": ("skeleton", (1, 3, 38, 17, 2), 512),
    "videomae_v2_small": ("video", (1, 3, 16, 224, 224), 1536),
    "yunet_mit": ("input", (1, 3, 640, 640), 512),
}
OUTPUT_SHAPES = {
    "pose_672x384": {"output0": (1, 56, 5292)},
    "dyadgcn_lite": {"logits": (1, 2)},
    "videomae_v2_small": {"logits": (1, 2)},
    "yunet_mit": {
        f"{head}_{stride}": (1, (640 // stride) ** 2, channels)
        for head, channels in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10))
        for stride in (8, 16, 32)
    },
}
OUTPUTS = {name: set(shapes) for name, shapes in OUTPUT_SHAPES.items()}
YUNET_OUTPUTS = OUTPUTS["yunet_mit"]
FILES = {f"{name}.onnx" for name in SPECS} | {"fusion_config.json"}
INDEX = "fp16.json"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_sources(folder: Path) -> dict[str, str]:
    checksums = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split()
        if name not in FILES or name in checksums:
            raise ValueError(f"Unexpected or duplicate source: {name}")
        path = folder / name
        if path.stat().st_size == 0 or digest(path) != sha:
            raise ValueError(f"Invalid source: {name}")
        checksums[name] = sha
    if checksums.keys() != FILES:
        raise ValueError("Incomplete ONNX checksums")
    return checksums


def filename(name: str) -> str:
    return f"{name}_fp16.engine"


def index_for(sources: dict, folder: Path) -> dict:
    plans = {}
    for name in SPECS:
        plan = folder / filename(name)
        if not plan.is_file() or not plan.stat().st_size:
            raise ValueError(f"Missing or empty engine: {name}")
        plans[name] = digest(plan)
    return {"schema": 1, "sources": sources, "engines": plans}


def verify_pack(onnx: Path, folder: Path) -> dict:
    expected = index_for(verify_sources(onnx), folder)
    if json.loads((folder / INDEX).read_text(encoding="utf-8")) != expected:
        raise ValueError("Stale or corrupted TensorRT plans. Rebuild on this device.")
    return expected


def build_one(name: str, source: Path, destination: Path) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if not builder.platform_has_fast_fp16:
        raise RuntimeError("FP16 is unavailable on this GPU")
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        raise RuntimeError(str([str(parser.get_error(i)) for i in range(parser.num_errors)]))
    key, shape, workspace = SPECS[name]
    outputs = {network.get_output(i).name for i in range(network.num_outputs)}
    if network.num_inputs != 1 or outputs != OUTPUTS[name] or network.get_input(0).name != key:
        raise ValueError(f"Unexpected network I/O: {name}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace << 20)
    config.set_flag(trt.BuilderFlag.FP16)
    if name == "videomae_v2_small":
        # FP16 permission alone can produce an entirely FP32 transformer.
        # Constrain the learned projections, leaving softmax, normalization and
        # attention score accumulation to TensorRT's numerical safeguards.
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.MATRIX_MULTIPLY and len(layer.get_input(1).shape) == 2:
                layer.precision = trt.float16
                layer.set_output_type(0, trt.float16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if -1 in network.get_input(0).shape:
        profile = builder.create_optimization_profile()
        profile.set_shape(key, shape, shape, shape)
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError(f"Invalid input profile: {name}")
    elif tuple(network.get_input(0).shape) != shape:
        raise ValueError(f"Unexpected input shape: {name}")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"Failed to build {name}")
    destination.write_bytes(bytes(plan))


def build(onnx: Path, folder: Path) -> None:
    sources = verify_sources(onnx)
    folder.mkdir(parents=True, exist_ok=True)
    # Publish only after all builds succeed. An interrupted swap invalidates the index.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        for name in SPECS:
            print(f"[BUILD] {name} FP16", flush=True)
            build_one(name, onnx / f"{name}.onnx", stage / filename(name))
        index = index_for(sources, stage)
        if verify_sources(onnx) != sources:
            raise RuntimeError("ONNX files changed during build")
        (stage / INDEX).write_text(json.dumps(index, indent=2), encoding="utf-8")
        for file in [filename(n) for n in SPECS] + [INDEX]:
            (stage / file).replace(folder / file)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3] / "models"
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    args.add_argument("--output", type=Path, default=root / "trt")
    opts = args.parse_args()
    if not opts.check:
        build(root / "onnx", opts.output)
    verify_pack(root / "onnx", opts.output)
    print("[OK] 4 ONNX sources, fusion config and 4 matching engines. Execution still needs verification.")
