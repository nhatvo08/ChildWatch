"""Multi-engine AI inference backend for ChildWatch (Full Config A).

Supports TensorRT native (Jetson Orin Nano), ONNXRuntime (TensorRT/CUDA/CPU),
PyTorch Direct CUDA (Windows Dev GPU), and Smoke-Test fallback, with a single
persistent Semaphore(1) worker thread for Tier 2B VideoMAE-v2-Small.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from backend.app.ai.dyad_tracker import PersonPose
from backend.app.ai.frame_ops import prepare_tier2b_clip_into
from backend.app.ai.person_tracker import _IoUPersonTracker, decode_pose_onnx
from backend.app.ai.temporal import fused_probability
from backend.app.core.config import AppConfig, RuntimePaths, resolve_safe_path


def _supports_fast_torch_fp16(
    device_name: str | None = None,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True only on GPUs with native Tensor Core FP16 acceleration (excludes GTX 16xx)."""
    override = os.environ.get("CHILDWATCH_POSE_FP16", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False

    if capability is None or device_name is None:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            if capability is None:
                capability = tuple(int(v) for v in torch.cuda.get_device_capability(0))
            if device_name is None:
                device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            return False

    major, minor = int(capability[0]), int(capability[1])
    name_upper = str(device_name).upper()
    if any(tag in name_upper for tag in ("GTX 16", "1650", "1660", "1630")):
        return False
    return major >= 8 or (major == 7 and minor >= 5)


class _ModelBackend:
    """Runtime inference wrapper: TensorRT -> ONNXRuntime CUDA -> PyTorch/CPU -> Smoke Fallback."""

    def __init__(
        self,
        config: AppConfig,
        paths: RuntimePaths,
        *,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.paths = paths
        self._clock_fn: Callable[[], float] = clock_fn or time.monotonic
        self.active_model_id: str | None = None
        self.mode: str = "smoke_test_fallback"
        self.model_version: str = "safecam-a-smoke-fallback"
        self._tier2b_sem = threading.Semaphore(1)
        self._tier2b_cache_lock = threading.Lock()
        self._tier2b_scores: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
        self._tier2b_input_buf: np.ndarray = np.empty((1, 3, 16, 224, 224), dtype=np.float32)
        self._tier2b_scratch_f32: np.ndarray = np.empty((224, 224, 3), dtype=np.float32)
        self._tier2b_job_queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue(maxsize=1)
        self._tier2b_worker_lock = threading.Lock()
        self._tier2b_worker: threading.Thread | None = None
        self._tier2b_closed: bool = False
        self._tier2b_error_count: int = 0
        self._tier2b_last_error_log_mono: float = 0.0
        self._generation = 0

        self._ort_providers: list[Any] = ["CPUExecutionProvider"]
        self._ort_provider_names: list[str] = ["CPUExecutionProvider"]
        self.pose_valid = False
        self._pose_lock = threading.Lock()
        self._pose_warmup_done = threading.Event()
        self._pose_warmup_wait_sec = 5.0
        self._pose_yolo: Any | None = None
        self._pose_torch_net: Any | None = None
        self._pose_device: str = "cpu"
        self._pose_half: bool = False
        self._pose_tracker = _IoUPersonTracker()
        self._pose_ort: Any | None = None
        self._dyad_ort: Any | None = None
        self._vmae_ort: Any | None = None
        self._vmae_ort_loaded: Any | None = None
        self._vmae_torch_net: Any | None = None
        self._vmae_half: bool = False
        self._vmae_torch_warmed: bool = False
        self._fusion_cfg: dict[str, Any] = {
            "alpha": 0.45,
            "beta": 0.55,
            "occlusion_slope": 0.35,
            "temperature": 1.0,
            "yellow_threshold": 0.52,
            "red_threshold": 0.86,
        }
        self.native: dict[str, Any] = {}
        if os.getenv("CHILDWATCH_TRT_REQUIRED") == "1":
            from .trt_runtime import load

            if tuple(config.pipeline.input_size) != (672, 384):
                raise ValueError("Jetson requires 672x384 pose input")
            folder = paths.models_onnx_dir
            self.native = load(folder, paths.models_trt_dir)
            self._fusion_cfg.update(json.loads((folder / "fusion_config.json").read_text(encoding="utf-8")))
            self._pose_ort = self.native["pose_672x384"]
            self._dyad_ort = self.native["dyadgcn_lite"]
            self._vmae_ort = self.native["videomae_v2_small"]
            self._vmae_ort_loaded = self._vmae_ort
            self._ort_provider_names = []
            self.mode = self.active_model_id = "dual_stream_onnx"
            self.model_version = "safecam-a-1.0.0-trt"
            self._pose_warmup_done.set()
            logging.getLogger(__name__).info(
                "Pose backend ready: engine=tensorrt_native device=gpu half=trt_fp16"
            )
            logging.getLogger(__name__).info(
                "VideoMAE backend ready: engine=tensorrt_native device=gpu half=trt_fp16"
            )
        else:
            self._load_available_models()

    def _now_mono(self) -> float:
        fn = getattr(self, "_clock_fn", None)
        return fn() if fn is not None else time.monotonic()

    @property
    def has_pose(self) -> bool:
        return (
            self._pose_ort is not None
            or self._pose_torch_net is not None
            or self._pose_yolo is not None
        )

    @property
    def has_dyad(self) -> bool:
        return self._dyad_ort is not None

    @property
    def has_vmae(self) -> bool:
        return self._vmae_ort is not None or self._vmae_torch_net is not None

    @property
    def fusion_cfg(self) -> dict[str, Any]:
        return self._fusion_cfg

    def has_pending_tier2b_scores(self) -> bool:
        with self._tier2b_cache_lock:
            return bool(self._tier2b_scores)

    def _create_ort_session(self, ort_mod: Any, sess_opts: Any, model_file: Path) -> Any:
        try:
            return ort_mod.InferenceSession(
                str(model_file), sess_options=sess_opts, providers=self._ort_providers
            )
        except Exception:
            fallback = [p[0] if isinstance(p, tuple) else p for p in self._ort_providers]
            return ort_mod.InferenceSession(
                str(model_file), sess_options=sess_opts, providers=fallback
            )

    def _build_pose_persons(
        self,
        raw_output: np.ndarray,
        fw: int,
        fh: int,
        w_cfg: int,
        h_cfg: int,
        timestamp_sec: float,
    ) -> list[PersonPose]:
        box_tuples, kpts_list = decode_pose_onnx(raw_output, fw, fh, w_cfg, h_cfg, conf_thresh=0.25)
        self.pose_valid = True
        if not box_tuples:
            return []
        tids = self._pose_tracker.assign(box_tuples, timestamp_sec=timestamp_sec)
        return [
            PersonPose(
                track_id=tids[idx],
                bbox=box_tuples[idx],
                keypoints=kpts_list[idx],
                timestamp_sec=timestamp_sec,
            )
            for idx in range(len(box_tuples))
        ]

    def _load_available_models(self) -> None:
        has_ort_cuda = False
        ort_mod: Any | None = None
        sess_opts: Any | None = None
        try:
            import onnxruntime as ort

            ort_mod = ort
            avail = ort.get_available_providers()
            if "TensorrtExecutionProvider" in avail:
                trt_cache_dir = self.paths.models_trt_dir / "ort_cache"
                trt_cache_dir.mkdir(parents=True, exist_ok=True)
                trt_opts: dict[str, Any] = {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(trt_cache_dir),
                    "trt_max_workspace_size": str(1024 * 1024 * 1024),
                }
                self._ort_providers = [
                    ("TensorrtExecutionProvider", trt_opts),
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
                self._ort_provider_names = [
                    "TensorrtExecutionProvider(FP16+Cache)",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
                has_ort_cuda = True
            elif "CUDAExecutionProvider" in avail:
                self._ort_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._ort_provider_names = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                has_ort_cuda = True
            else:
                self._ort_providers = ["CPUExecutionProvider"]
                self._ort_provider_names = ["CPUExecutionProvider"]

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.inter_op_num_threads = 1

            dyad_path = resolve_safe_path(self.config.pipeline.dyadgcn_onnx, self.paths.repo_root)
            if dyad_path.is_file():
                self._dyad_ort = self._create_ort_session(ort_mod, sess_opts, dyad_path)

            vmae_path = resolve_safe_path(self.config.pipeline.videomae_small_onnx, self.paths.repo_root)
            if vmae_path.is_file():
                self._vmae_ort = self._create_ort_session(ort_mod, sess_opts, vmae_path)
                self._vmae_ort_loaded = self._vmae_ort
        except Exception:
            self._dyad_ort = None
            self._vmae_ort = None
            self._vmae_ort_loaded = None

        # Dev Windows acceleration (Option 3A): when ORT is CPU-only, prefer PyTorch Direct CUDA
        # using models/checkpoints/videomae_v2_small_best.pt (lazy import; never required on Jetson).
        if not has_ort_cuda:
            vmae_ckpt = self.paths.repo_root / "models" / "checkpoints" / "videomae_v2_small_best.pt"
            arch_file = self.paths.repo_root / "training" / "scripts" / "models_arch.py"
            if vmae_ckpt.is_file() and arch_file.is_file():
                try:
                    import importlib.util
                    import torch

                    if torch.cuda.is_available():
                        spec = importlib.util.spec_from_file_location(
                            "_childwatch_models_arch", str(arch_file)
                        )
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            model_cls = getattr(mod, "VideoMAEv2Small", None)
                            if model_cls is not None:
                                ckpt = torch.load(str(vmae_ckpt), map_location="cpu", weights_only=False)
                                state = (
                                    ckpt["model_state_dict"]
                                    if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                                    else ckpt
                                )
                                net = model_cls(num_classes=2)
                                net.load_state_dict(state, strict=True)
                                self._vmae_half = _supports_fast_torch_fp16()
                                self._vmae_torch_net = net.to("cuda:0").eval()
                except Exception:
                    self._vmae_torch_net = None
                    self._vmae_half = False

        vmae_engine = (
            "onnxruntime_gpu"
            if (self._vmae_ort is not None and has_ort_cuda)
            else (
                "pytorch_direct_cuda"
                if self._vmae_torch_net is not None
                else ("onnxruntime_cpu" if self._vmae_ort is not None else "none")
            )
        )
        logging.getLogger(__name__).info(
            "VideoMAE backend ready: engine=%s device=%s half=%s",
            vmae_engine,
            "cuda:0" if self._vmae_torch_net is not None else ("gpu" if has_ort_cuda else "cpu"),
            self._vmae_half,
        )

        fusion_path = self.paths.models_onnx_dir / "fusion_config.json"
        if fusion_path.is_file():
            try:
                loaded = json.loads(fusion_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._fusion_cfg.update(loaded)
            except Exception:
                pass

        # Load Pose model:
        # 1) Outside the native Jetson service, prefer ONNXRuntime when CUDA is available.
        # 2) On Dev GPU with PyTorch CUDA + CPU-only ONNXRuntime: local .pt on CUDA for 40+ FPS.
        pose_onnx = resolve_safe_path(self.config.pipeline.pose_onnx, self.paths.repo_root)
        pose_pt = self.paths.repo_root / "models" / "yolo26s-pose.pt"
        torch_cuda = False
        if pose_pt.is_file() and not has_ort_cuda:
            try:
                import torch

                torch_cuda = bool(torch.cuda.is_available())
            except Exception:
                torch_cuda = False

        if pose_onnx.is_file() and ort_mod is not None and sess_opts is not None and (
            has_ort_cuda or not (pose_pt.is_file() and torch_cuda)
        ):
            try:
                self._pose_ort = self._create_ort_session(ort_mod, sess_opts, pose_onnx)
            except Exception:
                self._pose_ort = None

        if self._pose_ort is None:
            try:
                from ultralytics import YOLO

                fast_fp16 = _supports_fast_torch_fp16() if torch_cuda else False
                if pose_pt.is_file() and torch_cuda and not has_ort_cuda:
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0"
                    self._pose_half = fast_fp16
                elif pose_onnx.is_file():
                    self._pose_yolo = YOLO(str(pose_onnx), task="pose")
                    self._pose_device = "0" if has_ort_cuda else "cpu"
                    self._pose_half = False
                elif pose_pt.is_file():
                    self._pose_yolo = YOLO(str(pose_pt), task="pose")
                    self._pose_device = "0" if torch_cuda else "cpu"
                    self._pose_half = fast_fp16
            except Exception:
                self._pose_yolo = None

        # Extract fused PyTorch nn.Module on CUDA to bypass Ultralytics .predict() per-frame wrapper overhead
        if self._pose_yolo is not None and self._pose_device != "cpu" and pose_pt.is_file():
            try:
                import torch

                if torch.cuda.is_available() and hasattr(self._pose_yolo, "model"):
                    torch.backends.cudnn.benchmark = True
                    net = self._pose_yolo.model
                    if hasattr(net, "fuse"):
                        net = net.fuse(verbose=False)
                    net = net.to("cuda:0").eval()
                    self._pose_torch_net = net.half() if self._pose_half else net.float()
            except Exception:
                self._pose_torch_net = None

        pose_engine = (
            "onnxruntime_gpu"
            if (self._pose_ort is not None and has_ort_cuda)
            else (
                "onnxruntime_cpu"
                if self._pose_ort is not None
                else (
                    "pytorch_direct_cuda"
                    if self._pose_torch_net is not None
                    else ("pytorch_yolo" if self._pose_yolo is not None else "none")
                )
            )
        )
        logging.getLogger(__name__).info(
            "Pose backend ready: engine=%s device=%s half=%s",
            pose_engine,
            self._pose_device if self._pose_yolo is not None else ("gpu" if has_ort_cuda else "cpu"),
            self._pose_half,
        )

        # Pre-warm Pose kernels in background; infer_pose waits cleanly if warmup is still in progress
        if self.has_pose:
            threading.Thread(
                target=self._warmup_pose,
                name="yolo-pose-warmup",
                daemon=True,
            ).start()
        else:
            self._pose_warmup_done.set()

        if self.has_dyad and self.has_vmae:
            self.mode = "dual_stream_onnx"
            self.model_version = "safecam-a-1.0.0"
            self.active_model_id = "dual_stream_onnx"
        elif self.has_pose:
            self.mode = "smoke_test_pose_fallback"
            self.model_version = "safecam-a-smoke-fallback"
            self.active_model_id = "pose_fallback"
        else:
            self.mode = "smoke_test_motion_fallback"
            self.model_version = "safecam-a-smoke-fallback"
            self.active_model_id = "motion_fallback"

    def _warmup_pose(self) -> None:
        try:
            if not self.has_pose:
                return
            with self._pose_lock:
                if self._pose_warmup_done.is_set():
                    return
                try:
                    w_cfg, h_cfg = self.config.pipeline.input_size
                    if self._pose_ort is not None:
                        inp_name = self._pose_ort.get_inputs()[0].name
                        dummy_t = np.zeros((1, 3, h_cfg, w_cfg), dtype=np.float32)
                        self._pose_ort.run(None, {inp_name: dummy_t})
                    elif self._pose_torch_net is not None:
                        import torch

                        dtype = torch.float16 if self._pose_half else torch.float32
                        with torch.inference_mode():
                            dummy_g = torch.zeros((1, 3, h_cfg, w_cfg), device="cuda:0", dtype=dtype)
                            _ = self._pose_torch_net(dummy_g)
                            torch.cuda.synchronize()
                    elif self._pose_yolo is not None:
                        dummy = np.zeros((h_cfg, w_cfg, 3), dtype=np.uint8)
                        self._pose_yolo.predict(
                            dummy,
                            imgsz=(h_cfg, w_cfg),
                            device=self._pose_device,
                            half=self._pose_half,
                            verbose=False,
                            conf=0.25,
                        )
                except Exception:
                    pass
        finally:
            self._pose_warmup_done.set()

    def prune_stale_scores(self, active_pair_ids: set[tuple[int, int]], max_keep: int = 24) -> None:
        """Prevent unbounded RAM growth during 24/7 Jetson operation."""
        with self._tier2b_cache_lock:
            if len(self._tier2b_scores) <= max_keep:
                return
            stale = [pid for pid in self._tier2b_scores if pid not in active_pair_ids]
            for pid in stale:
                self._tier2b_scores.pop(pid, None)
                if len(self._tier2b_scores) <= max_keep:
                    break

    def reset_tracking(self) -> None:
        self._generation += 1
        self._pose_tracker.reset()
        with self._tier2b_cache_lock:
            self._tier2b_scores.clear()

    def select(self, model_id: str) -> bool:
        if model_id == "motion_fallback":
            self._pose_ort = self._pose_torch_net = self._pose_yolo = self._dyad_ort = self._vmae_ort = None
            self._vmae_ort_loaded = self._vmae_torch_net = None
        elif model_id == "pose_fallback" and self.has_pose:
            self._dyad_ort = self._vmae_ort = self._vmae_ort_loaded = self._vmae_torch_net = None
        elif model_id == "dual_stream_onnx" and self.mode == model_id and self.has_pose:
            return True
        else:
            return False
        self.mode = "smoke_test_" + model_id
        self.model_version = "demo-" + model_id
        self.active_model_id = model_id
        return True

    def infer_pose(self, frame: np.ndarray, timestamp_sec: float) -> list[PersonPose]:
        """Run YOLO26s-pose (672x384) via TensorRT/ONNXRuntime or direct PyTorch + 2-pass tracker."""
        self.pose_valid = False
        if not self._pose_warmup_done.is_set():
            acquired = self._pose_lock.acquire(timeout=self._pose_warmup_wait_sec)
        else:
            acquired = self._pose_lock.acquire(blocking=False)
        if not acquired:
            return []
        try:
            w_cfg, h_cfg = self.config.pipeline.input_size
            if self._pose_ort is not None:
                fh, fw = frame.shape[:2]
                resized = frame if (fw == w_cfg and fh == h_cfg) else cv2.resize(frame, (w_cfg, h_cfg))
                blob = cv2.dnn.blobFromImage(
                    resized,
                    scalefactor=1.0 / 255.0,
                    size=(w_cfg, h_cfg),
                    swapRB=True,
                    crop=False,
                )
                inp_name = self._pose_ort.get_inputs()[0].name
                raw = self._pose_ort.run(None, {inp_name: blob})[0]
                return self._build_pose_persons(raw, fw, fh, w_cfg, h_cfg, timestamp_sec)

            if self._pose_torch_net is not None:
                import torch

                fh, fw = frame.shape[:2]
                resized = frame if (fw == w_cfg and fh == h_cfg) else cv2.resize(frame, (w_cfg, h_cfg))
                dtype = torch.float16 if self._pose_half else torch.float32
                with torch.inference_mode():
                    tensor = torch.from_numpy(resized).to("cuda:0", non_blocking=True)
                    tensor = tensor.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype).mul_(1.0 / 255.0)
                    raw_out = self._pose_torch_net(tensor)
                    pred = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
                    raw_np = pred.float().cpu().numpy()
                return self._build_pose_persons(raw_np, fw, fh, w_cfg, h_cfg, timestamp_sec)

            if self._pose_yolo is not None:
                results = self._pose_yolo.predict(
                    frame,
                    imgsz=(h_cfg, w_cfg),
                    device=self._pose_device,
                    half=self._pose_half,
                    verbose=False,
                    conf=0.25,
                )
                persons: list[PersonPose] = []
                if results:
                    r0 = results[0]
                    boxes = r0.boxes
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        box_tuples = [
                            (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in xyxy
                        ]
                        tids = self._pose_tracker.assign(box_tuples, timestamp_sec=timestamp_sec)
                        kpts = r0.keypoints
                        kpts_data = (
                            np.asarray(kpts.data.cpu().numpy(), dtype=np.float32)
                            if (kpts is not None and kpts.data is not None)
                            else None
                        )
                        n_kpts = len(kpts_data) if kpts_data is not None else 0
                        for idx, box in enumerate(box_tuples):
                            kp = (
                                kpts_data[idx]
                                if idx < n_kpts
                                else np.zeros((17, 3), dtype=np.float32)
                            )
                            persons.append(
                                PersonPose(
                                    track_id=tids[idx],
                                    bbox=box,
                                    keypoints=kp,
                                    timestamp_sec=timestamp_sec,
                                )
                            )
                self.pose_valid = True
                return persons
        except Exception:
            self.pose_valid = False
            return []
        finally:
            if self.pose_valid and not self._pose_warmup_done.is_set():
                self._pose_warmup_done.set()
            self._pose_lock.release()
        return []

    def _ensure_tier2b_worker(self) -> bool:
        """Lazily start the single persistent daemon worker thread for Tier 2B (GC-safe via weakref)."""
        with self._tier2b_worker_lock:
            if self._tier2b_closed:
                return False
            if self._tier2b_worker is not None and self._tier2b_worker.is_alive():
                return True
            worker = threading.Thread(
                target=self._tier2b_worker_entry,
                args=(weakref.ref(self), self._tier2b_job_queue),
                name="tier2b-videomae-worker",
                daemon=True,
            )
            self._tier2b_worker = worker
            worker.start()
            return True

    def _warmup_vmae_torch_once(self) -> None:
        if self._vmae_torch_net is None or self._vmae_torch_warmed:
            return
        self._vmae_torch_warmed = True
        try:
            import torch

            with torch.inference_mode():
                dummy = torch.zeros((1, 3, 16, 224, 224), device="cuda:0", dtype=torch.float32)
                if self._vmae_half:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _ = self._vmae_torch_net(dummy)
                else:
                    _ = self._vmae_torch_net(dummy)
                torch.cuda.synchronize()
        except Exception:
            pass

    def warmup_tier2b(self) -> None:
        """Trigger a one-time background CUDA warmup on the persistent worker when a stream starts."""
        if self._vmae_torch_net is None or self._vmae_torch_warmed or self._tier2b_closed:
            return
        if not self._tier2b_sem.acquire(blocking=False):
            return
        try:
            if self._ensure_tier2b_worker():
                self._tier2b_job_queue.put_nowait(("__warmup__",))
            else:
                self._tier2b_sem.release()
        except Exception:
            self._tier2b_sem.release()

    @staticmethod
    def _tier2b_worker_entry(
        backend_ref: weakref.ReferenceType[_ModelBackend],
        job_q: queue.Queue[tuple[Any, ...] | None],
    ) -> None:
        while True:
            try:
                job = job_q.get(timeout=1.0)
            except queue.Empty:
                if backend_ref() is None:
                    return
                continue
            if job is None:
                return
            backend = backend_ref()
            if backend is None:
                return
            if job[0] == "__warmup__":
                try:
                    backend._warmup_vmae_torch_once()
                finally:
                    backend._tier2b_sem.release()
            else:
                backend._run_tier2b_async(*job)
            del backend

    def close(self, timeout: float = 2.0) -> None:
        """Stop the persistent Tier 2B background worker cleanly without leaking threads."""
        with self._tier2b_worker_lock:
            self._tier2b_closed = True
            worker = self._tier2b_worker
        if worker is not None and worker.is_alive():
            # Drain any unstarted queued job so the stop sentinel fits without hitting queue.Full.
            while True:
                try:
                    dropped = self._tier2b_job_queue.get_nowait()
                except queue.Empty:
                    break
                if dropped is not None:
                    try:
                        self._tier2b_sem.release()
                    except ValueError:
                        pass
            try:
                self._tier2b_job_queue.put(None, timeout=timeout)
            except queue.Full:
                pass
            worker.join(timeout=timeout)
        with self._tier2b_worker_lock:
            if self._tier2b_worker is worker and (worker is None or not worker.is_alive()):
                self._tier2b_worker = None
        self._vmae_torch_net = None

    def _infer_tier2b_logits(self, clip: np.ndarray) -> np.ndarray:
        """Run VideoMAE-v2-Small on a C-contiguous (1, 3, 16, 224, 224) float32 tensor."""
        torch_net = self._vmae_torch_net
        if torch_net is not None and (self._vmae_ort is None or self._vmae_ort is self._vmae_ort_loaded):
            import torch

            with torch.inference_mode():
                tensor = torch.from_numpy(clip).to("cuda:0", non_blocking=True)
                if self._vmae_half:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits_t = torch_net(tensor)
                else:
                    logits_t = torch_net(tensor)
                return logits_t[0].float().cpu().numpy()
        inp_name = self._vmae_ort.get_inputs()[0].name
        return np.asarray(self._vmae_ort.run(None, {inp_name: clip})[0][0], dtype=np.float32)

    def _run_tier2b_async(
        self,
        pair_id: tuple[int, int],
        frames_16: list[np.ndarray],
        generation: int,
        started: float,
        margin_a: float,
        occ: float,
        source_time: float,
        bgr_input: bool = True,
    ) -> None:
        try:
            clip = prepare_tier2b_clip_into(
                frames_16,
                self._tier2b_input_buf,
                bgr_input=bgr_input,
                scratch_f32=self._tier2b_scratch_f32,
            )
            logits = self._infer_tier2b_logits(clip)
            if logits.ndim == 0 or len(logits) == 1:
                val = float(logits.reshape(-1)[0])
                prob = float(1.0 / (1.0 + np.exp(-val)))
            else:
                ex = np.exp(logits - np.max(logits))
                prob = float(ex[1] / np.sum(ex))
            with self._tier2b_cache_lock:
                if self._generation == generation:
                    margin = val if logits.size == 1 else float(logits[1] - logits[0])
                    self._tier2b_scores[pair_id] = (
                        float(1 / (1 + np.exp(-np.clip(margin_a, -40, 40)))),
                        prob,
                        fused_probability(margin_a, margin, occ, self._fusion_cfg),
                        started,
                        source_time,
                    )
        except Exception as exc:
            self._tier2b_error_count += 1
            now_mono = self._now_mono()
            if now_mono - self._tier2b_last_error_log_mono >= 5.0:
                self._tier2b_last_error_log_mono = now_mono
                logging.getLogger(__name__).warning(
                    "Tier 2B inference error (count=%d): %s",
                    self._tier2b_error_count,
                    exc,
                )
        finally:
            self._tier2b_sem.release()

    def infer_tier2a(self, dyad_tensor: np.ndarray | None) -> tuple[float | None, float | None]:
        """Run Tier 2A (DyadGCN-Lite) on a (3, 38, 17, 2) tensor and return (prob, logit_margin)."""
        if self._dyad_ort is None or dyad_tensor is None:
            return None, None
        try:
            inp_name = self._dyad_ort.get_inputs()[0].name
            x = np.expand_dims(dyad_tensor, axis=0).astype(np.float32)
            logits = self._dyad_ort.run(None, {inp_name: x})[0][0]
            margin_a = float(logits.reshape(-1)[0]) if logits.size == 1 else float(logits[1] - logits[0])
            if logits.ndim == 0 or len(logits) == 1:
                val = float(logits.reshape(-1)[0])
                s2a = float(1.0 / (1.0 + np.exp(-val)))
            else:
                ex = np.exp(logits - np.max(logits))
                s2a = float(ex[1] / np.sum(ex))
            return s2a, margin_a
        except Exception:
            return None, None

    def launch_tier2b(
        self,
        pair_id: tuple[int, int],
        roi_frames: Any | None,
        margin_a: float | None,
        occlusion_ratio: float,
        source_time: float,
        *,
        bgr_input: bool = True,
    ) -> bool:
        """Acquire Semaphore(1) and dispatch Tier 2B (VideoMAE-v2-Small) to the single persistent worker."""
        if (
            not self.has_vmae
            or margin_a is None
            or roi_frames is None
            or len(roi_frames) < 16
            or self._tier2b_closed
        ):
            return False
        if not self._tier2b_sem.acquire(blocking=False):
            return False
        try:
            if not self._ensure_tier2b_worker():
                self._tier2b_sem.release()
                return False
            frames_16 = list(roi_frames)[-16:]
            self._tier2b_job_queue.put_nowait(
                (
                    pair_id,
                    frames_16,
                    self._generation,
                    self._now_mono(),
                    margin_a,
                    occlusion_ratio,
                    source_time,
                    bgr_input,
                )
            )
            return True
        except Exception:
            self._tier2b_sem.release()
            return False

    def score_dyad(
        self,
        pair_id: tuple[int, int],
        dyad_tensor: np.ndarray | None,
        roi_frames_16: list[np.ndarray] | None,
        occlusion_ratio: float,
        fallback_motion_energy: float,
        source_time: float,
    ) -> tuple[float, float, float]:
        """Return (score_2a, score_2b, fusion_score) in [0, 1] without blocking MJPEG."""
        s2a, margin_a = self.infer_tier2a(dyad_tensor)
        self.launch_tier2b(
            pair_id=pair_id,
            roi_frames=roi_frames_16,
            margin_a=margin_a,
            occlusion_ratio=occlusion_ratio,
            source_time=source_time,
        )

        if self.has_vmae:
            return round(s2a or 0.0, 4), 0.0, 0.0
        if s2a is not None:
            return s2a, 0.0, s2a
        base = float(np.clip(fallback_motion_energy, 0.0, 0.88))
        return round(base, 4), round(base, 4), round(base, 4)

    def completed(
        self,
        now: float,
        source_time: float | None = None,
        max_age_sec: float = 6.0,
    ) -> dict[tuple[int, int], tuple[float, float, float, float, float]]:
        """Consume each RGB result once with its original skeleton, even if the pair separated."""
        with self._tier2b_cache_lock:
            ready, self._tier2b_scores = self._tier2b_scores, {}
        out: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}
        for pid, value in ready.items():
            if source_time is not None and len(value) >= 5:
                age = source_time - value[4]
            else:
                age = now - value[3]
            if age <= max_age_sec:
                out[pid] = value
        return out
