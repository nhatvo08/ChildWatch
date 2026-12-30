"""FastAPI entrypoint for ChildWatch (SafeCam AI — Full Config A).

Exposes GET /health, stream & events APIs (Prompt 5), Training Studio APIs
(Prompt 6), security headers, and conditionally mounts static frontend/out/
at '/' so Jetson Orin Nano serves the full Web App on port 8000 without Node.js.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.ai.pipeline import CameraPipelineWorker
from backend.app.api import events as events_api
from backend.app.api import notifications as notifications_api
from backend.app.api import stream as stream_api
from backend.app.api import training as training_api
from backend.app.core.config import (
    AppConfig,
    RuntimePaths,
    get_settings,
    resolve_safe_path,
)
from fastapi.exceptions import RequestValidationError
from backend.app.api import operations, camera
from backend.app.core import access, delivery
from backend.app.core.db import EventDatabase
from backend.app.core.job_runner import TrainingJobRunner
from backend.app.core.notifier import AlertNotifier

APP_VERSION = "2.0.0"


def _inspect_model_artifacts(config: AppConfig, paths: RuntimePaths) -> dict[str, dict[str, bool]]:
    """Inspect presence of the 4 Config A ONNX models and TensorRT FP16 engines."""
    root = paths.repo_root
    return {
        "pose_672x384": {
            "onnx": resolve_safe_path(config.pipeline.pose_onnx, root).is_file(),
            "trt": resolve_safe_path(config.pipeline.pose_trt, root).is_file(),
        },
        "dyadgcn_lite": {
            "onnx": resolve_safe_path(config.pipeline.dyadgcn_onnx, root).is_file(),
            "trt": resolve_safe_path(config.pipeline.dyadgcn_trt, root).is_file(),
        },
        "videomae_v2_small": {
            "onnx": resolve_safe_path(config.pipeline.videomae_small_onnx, root).is_file(),
            "trt": resolve_safe_path(config.pipeline.videomae_small_trt, root).is_file(),
        },
        "yunet_mit": {
            "onnx": resolve_safe_path(config.privacy.yunet_onnx, root).is_file(),
            "trt": (paths.models_trt_dir / "yunet_mit_fp16.engine").is_file(),
        },
    }


def create_app(db_path_override: str | None = None) -> FastAPI:
    """Create and configure the ChildWatch FastAPI application."""
    started_at = time.monotonic()
    config, paths, zone_mask = get_settings()
    config = config.model_copy(deep=True)

    db_path = (
        paths.events_db_path
        if db_path_override is None
        else resolve_safe_path(db_path_override, paths.repo_root)
    )
    media_root = db_path.parent / "events"
    db = EventDatabase(db_path=db_path, media_root=media_root)
    notifier = AlertNotifier()
    worker = CameraPipelineWorker(
        config=config,
        paths=paths,
        zone_mask=zone_mask,
        db=db,
        notifier=notifier,
    )
    job_runner = TrainingJobRunner(repo_root=paths.repo_root)

    async def _periodic_purge_loop() -> None:
        while True:
            await asyncio.sleep(6 * 3600)
            try:
                await asyncio.to_thread(db.purge_expired, days=config.privacy.auto_purge_days)
            except Exception:
                pass

    def _send_disk_warning(message: str) -> None:
        delivery.deliver("tech", message, "")

    async def _periodic_disk_guard_loop() -> None:
        while True:
            await asyncio.sleep(15 * 60)
            try:
                await asyncio.to_thread(db.guard_disk_space, alert_callback=_send_disk_warning)
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        db.purge_expired(days=config.privacy.auto_purge_days)
        db.guard_disk_space(alert_callback=_send_disk_warning)
        monitor_task = asyncio.create_task(camera.monitor(_app.state))
        relay_task = asyncio.create_task(delivery.relay(db, config))
        purge_task = asyncio.create_task(_periodic_purge_loop())
        disk_guard_task = asyncio.create_task(_periodic_disk_guard_loop())

        if os.environ.get("CHILDWATCH_AUTOSTART_CAMERA", "").strip().lower() in ("1", "true", "yes"):
            src_type = os.environ.get("CHILDWATCH_AUTOSTART_SOURCE_TYPE", "rtsp").strip().lower()
            src_uri = os.environ.get("CHILDWATCH_AUTOSTART_SOURCE_URI", config.camera.rtsp_local).strip()
            if src_type in ("rtsp", "webcam", "video_file") and src_uri:
                try:
                    worker.start(
                        source_type=src_type,  # type: ignore[arg-type]
                        source_uri=src_uri,
                        anonymize_faces=True,
                        fall_channel_enabled=config.pipeline.channels.fall_rule_F,
                    )
                except Exception:
                    if worker.backend.native:
                        raise RuntimeError("Unable to start configured Jetson camera") from None
        try:
            yield
        finally:
            monitor_task.cancel()
            relay_task.cancel()
            disk_guard_task.cancel()
            await asyncio.gather(relay_task, monitor_task, disk_guard_task, return_exceptions=True)
            purge_task.cancel()
            try:
                await purge_task
            except asyncio.CancelledError:
                pass
            worker.stop()
            job_runner.stop_all()
            worker.backend.close()

    app = FastAPI(
        title="ChildWatch (SafeCam AI — Full Config A)",
        version=APP_VERSION,
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    cors_raw = os.environ.get("CHILDWATCH_CORS_ORIGINS", "").strip()
    if cors_raw:
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        if origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["Authorization", "Content-Type"],
            )

    app.state.config = config
    app.state.paths = paths
    app.state.zone_mask = zone_mask
    app.state.db = db
    app.state.access = access.Access(db)
    app.state.notifier = notifier
    app.state.worker = worker
    camera.initialize(app.state)
    app.state.job_runner = job_runner
    app.state.started_at = started_at
    app.state.frontend_out_mounted = False

    @app.middleware("http")
    async def apply_security_headers_and_optional_auth(request: Request, call_next: Any) -> Response:
        response = await access.guard(request, call_next)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "microphone=(), geolocation=()")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        return JSONResponse({"detail": "Dữ liệu gửi lên không hợp lệ."}, status_code=422)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Never leak internal tracebacks or filesystem paths to clients.
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        models = _inspect_model_artifacts(config, paths)
        ready_onnx = all(item["onnx"] for item in models.values())
        ready_trt = all(item["trt"] for item in models.values())
        evidence = {k: session.evidence() for k, session in worker.backend.native.items()}
        verified = sorted(k for k, item in evidence.items()
                          if item["successful_runs"] and item["fp16_layers"] and not item["errors"])
        return {
            "status": "ok",
            "version": APP_VERSION,
            "profile": "Full Config A",
            "device_id": config.device.device_id,
            "camera_id": config.camera.id,
            "config_loaded": True,
            "zone_type": config.camera.zone_type,
            "audio_enabled": config.privacy.audio_enabled,
            "weapon_channel_enabled": config.pipeline.channels.weapon_W,
            "tier2b_videomae_small_enabled": config.pipeline.tier2b_videomae_small_enabled,
            "pipeline_mode": worker.backend.mode,
            "ort_providers": worker.backend._ort_provider_names,
            "trt_execution": evidence,
            "verified_trt_fp16": verified,
            "session_providers": {
                k: v.get_providers() if v is not None else []
                for k, v in (
                    ("pose", worker.backend._pose_ort),
                    ("dyad", worker.backend._dyad_ort),
                    ("video", worker.backend._vmae_ort),
                    ("yunet", worker.backend.native.get("yunet_mit")),
                )
            },
            "yunet_ready": worker.privacy_blur.yunet_ready,
            "clock_offset_ms": getattr(worker, "_offset_ms", None),
            "last_frame_utc": worker.last_frame_utc,
            "camera_ok": worker._running and worker._tamper_ok,
            "auth_mode": app.state.access.mode,
            "shadow_mode": config.device.shadow_mode,
            "nvdec_active": worker._nvdec_active,
            "models": models,
            "inference_pack_ready": {"onnx": ready_onnx, "trt": ready_trt},
            "notifications": notifier.get_status(),
            "frontend_out_mounted": bool(app.state.frontend_out_mounted),
            "uptime_sec": int(time.monotonic() - started_at),
        }

    app.include_router(stream_api.router)
    app.include_router(events_api.router)
    app.include_router(operations.router)
    app.include_router(access.router)
    app.include_router(camera.router)
    app.include_router(notifications_api.router)
    app.include_router(training_api.router)

    # Conditionally mount static Next.js export (frontend/out/) last so API routes take priority.
    frontend_index = paths.frontend_out_dir / "index.html"
    if frontend_index.is_file():
        app.mount(
            "/",
            StaticFiles(directory=str(paths.frontend_out_dir), html=True),
            name="frontend_static",
        )
        app.state.frontend_out_mounted = True

    return app


_default_app: FastAPI | None = None
_default_app_lock = threading.Lock()


def __getattr__(name: str) -> Any:
    """Lazy PEP 562 entrypoint for `uvicorn backend.app.main:app` without eager model loading."""
    global _default_app
    if name == "app":
        if _default_app is None:
            with _default_app_lock:
                if _default_app is None:
                    _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
