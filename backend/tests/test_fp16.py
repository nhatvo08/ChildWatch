from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.ai import trt_pack as pack
from backend.app.ai.yunet import YuNet

MODELS = Path(__file__).resolve().parents[2] / "models"


def test_verified_integrity_and_failed_rebuild(tmp_path, monkeypatch):
    onnx = tmp_path / "onnx"
    trt = tmp_path / "trt"
    onnx.mkdir()
    checks = []
    for name in pack.FILES:
        file = onnx / name
        file.write_text(name)
        checks.append(pack.digest(file) + "  " + name)
    (onnx / "SHA256SUMS").write_text("\n".join(checks))
    monkeypatch.setattr(pack, "build_one", lambda n, s, d: d.write_text(n))
    pack.build(onnx, trt)
    assert len(pack.verify_pack(onnx, trt)["engines"]) == 4

    def interrupted(name, source, dest):
        if name == "yunet_mit":
            raise RuntimeError("interrupted")
        dest.write_text("changed")
    monkeypatch.setattr(pack, "build_one", interrupted)
    with pytest.raises(RuntimeError):
        pack.build(onnx, trt)
    pack.verify_pack(onnx, trt)
    face = trt / pack.filename("yunet_mit")
    face.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Stale"):
        pack.verify_pack(onnx, trt)
    face.unlink()
    with pytest.raises(ValueError, match="Missing"):
        pack.verify_pack(onnx, trt)
    (onnx / "fusion_config.json").write_text("changed")
    with pytest.raises(ValueError, match="Invalid source"):
        pack.verify_pack(onnx, trt)


def test_actual_graph_contract():
    onnx = pytest.importorskip("onnx")
    folder = MODELS / "onnx"
    if not (folder / "SHA256SUMS").exists():
        pytest.skip("local models required")
    pack.verify_sources(folder)
    for name, (key, shape, _) in pack.SPECS.items():
        graph = onnx.load(folder / (name + ".onnx")).graph
        assert [v.name for v in graph.input] == [key]
        assert {v.name for v in graph.output} == pack.OUTPUTS[name]
        assert all(d.dim_value in (0, n) for d, n in zip(
            graph.input[0].type.tensor_type.shape.dim, shape, strict=True))


def test_yunet_coordinates_and_invalid_result():
    class Fake:
        bad = False

        def run(self, keys, feed):
            assert feed["input"].shape == (1, 3, 640, 640)
            assert feed["input"][0, :, 1, 1].tolist() == [30, 60, 90]
            assert feed["input"][0, :, 639, 1].sum() == 0
            out = {}
            for key in keys:
                head, stride = key.split("_")
                c = {"kps": 10, "bbox": 4}.get(head, 1)
                out[key] = np.zeros((1, (640 // int(stride)) ** 2, c), np.float32)
            out["cls_8"][0, 810] = np.nan if self.bad else 1
            out["obj_8"][0, 810] = 1
            return [out[k] for k in keys]

    model = YuNet(Fake(), .15, .3)
    frame = np.full((720, 1280, 3), [30, 60, 90], np.uint8)
    assert model.detect(frame) == [[152, 152, 16, 16]]
    model.session.bad = True
    with pytest.raises(ValueError):
        model.detect(frame)


def test_inspector_never_counts_reformats_fp32_or_names():
    from backend.app.ai.trt_runtime import fp16_layers
    half = [{"Format/Datatype": "Row major linear FP16"}]
    layer = dict(LayerType="CaskConvolution", Inputs=half, Outputs=half)
    assert fp16_layers({"Layers": [layer, dict(layer, LayerType="Reformat"),
                                  dict(layer, Inputs=[{"Format/Datatype": "Float"}]),
                                  dict(layer, Outputs=[], Name="FP16")]}) == 1


def test_error_and_probe_do_not_pass():
    import threading
    from types import SimpleNamespace
    from backend.app.ai.trt_runtime import Session

    s = Session.__new__(Session)
    s.name, s.key, s.shape = "test", "in", (1,)
    s.lock = threading.Lock()
    s.names = ["in", "out"]
    s.outputs = ["out"]
    s.ptrs = {"in": 1, "out": 2}
    s.shapes = {"out": (1,)}
    s.layers, s.runs, s.errors, s.sha = 2, 0, 0, "a"*64
    import ctypes
    def copy(dst, src, size, direction):
        if direction == 2:
            ctypes.memset(dst, 0, size)
    s.cuda = SimpleNamespace(copy=copy, lib=SimpleNamespace(cudaFree=lambda ptr: None))
    s.ctx = SimpleNamespace(execute_v2=lambda ptrs: True)
    feed = {"in": np.ones(1)}
    s.run(None, feed, probe=True)
    assert s.evidence()["successful_runs"] == 0
    s.run(None, feed)
    s.ctx.execute_v2 = lambda ptrs: False
    with pytest.raises(RuntimeError):
        s.run(None, feed)
    assert s.evidence()["errors"] == s.evidence()["successful_runs"] == 1


def test_native_privacy_failure_blurs_everything():
    from backend.app.ai.privacy_blur import DoubleFaceBlur
    class Broken:
        def run(self, names, feed):
            raise RuntimeError("GPU")
    frame = np.random.default_rng(42).integers(0, 256, (384, 672, 3), dtype=np.uint8)
    result = DoubleFaceBlur(native_yunet=Broken()).blur_frame(frame)
    assert result.fail_closed_triggered and not np.array_equal(result.frame, frame)


def test_no_silent_fallback(monkeypatch, tmp_path):
    from backend.app.ai.pipeline import _ModelBackend
    from backend.app.core.config import load_app_config
    from types import SimpleNamespace

    monkeypatch.setenv("CHILDWATCH_TRT_REQUIRED", "1")
    paths = SimpleNamespace(models_onnx_dir=tmp_path, models_trt_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        _ModelBackend(load_app_config(), paths)


def test_clip_pipeline_on_actual_graphs_without_gpu(monkeypatch):
    """Check the four session interfaces on a local fixture. Never emit GPU evidence."""
    ort = pytest.importorskip("onnxruntime")
    from backend.app.ai import trt_runtime
    from backend.app.ai.pipeline import _ModelBackend
    from backend.app.core.config import build_runtime_paths, load_app_config
    from deploy.jetson.check_fp16_clip import exercise

    clip = MODELS.parent / "runtime/demo_clips/demo_fight_01.mp4"
    if not clip.is_file() or not (MODELS / "onnx/SHA256SUMS").exists():
        pytest.skip("Requires local clip and four ONNX models")

    class Reference:
        def __init__(self, path):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.get_inputs = self.session.get_inputs
            self.errors = self.runs = 0

        def run(self, outputs, feed):
            result = self.session.run(outputs, feed)
            self.runs += 1
            return result

    def load_reference(onnx, folder):
        return {k: Reference(onnx / (k + ".onnx")) for k in pack.SPECS}

    monkeypatch.setattr(trt_runtime, "load", load_reference)
    monkeypatch.setenv("CHILDWATCH_TRT_REQUIRED", "1")
    cfg = load_app_config()
    backend = _ModelBackend(cfg, build_runtime_paths(cfg))
    result = exercise(backend, clip)
    assert set(result["runs"]) == set(pack.SPECS)
    assert result["face_detections"] > 0


def test_yunet_opencv_reference():
    ort = pytest.importorskip("onnxruntime")
    clip = MODELS.parent / "runtime/demo_clips/demo_playful_01.mp4"
    path = MODELS / "onnx/yunet_mit.onnx"
    if not clip.is_file() or not path.is_file() or not hasattr(cv2, "FaceDetectorYN"):
        pytest.skip("Requires local clip, YuNet and OpenCV detector")
    cap = cv2.VideoCapture(str(clip))
    try:
        ok, frame = cap.read()
        assert ok
    finally:
        cap.release()
    image = cv2.resize(frame, (640, 640))
    native = YuNet(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]), .15, .30)
    reference = cv2.FaceDetectorYN.create(str(path), "", (640, 640), .15, .30, 500)
    faces = reference.detect(image)[1]
    assert faces is not None
    np.testing.assert_allclose(native.detect(image), faces[:, :4], atol=.1)
