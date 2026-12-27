"""FastAPI entrypoint for ChildWatch (SafeCam AI — Full Config A).

Exposes GET /health, stream & events APIs (Prompt 5), Training Studio APIs
(Prompt 6), security headers, and conditionally mounts static frontend/out/
at '/' so Jetson Orin Nano serves the full Web App on port 8000 without Node.js.
"""

from __future__ import annotations

import asyncio
import hmac
import os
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

    db_path = paths.events_db_path if db_path_override is None else resolve_safe_path(db_path_override, paths.repo_root)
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
                db.purge_expired(days=config.privacy.auto_purge_days)
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        db.purge_expired(days=config.privacy.auto_purge_days)
        purge_task = asyncio.create_task(_periodic_purge_loop())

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
                    pass
        try:
            yield
        finally:
            purge_task.cancel()
            try:
                await purge_task
            except asyncio.CancelledError:
                pass
            worker.stop()
            job_runner.stop_all()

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
    app.state.notifier = notifier
    app.state.worker = worker
    app.state.job_runner = job_runner
    app.state.started_at = started_at
    app.state.frontend_out_mounted = False

    @app.middleware("http")
    async def apply_security_headers_and_optional_auth(request: Request, call_next: Any) -> Response:
        expected_token = os.environ.get("CHILDWATCH_AUTH_TOKEN", "").strip()
        if expected_token and request.url.path.startswith("/api/"):
            auth_header = request.headers.get("Authorization", "")
            bearer = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""
            query_token = request.query_params.get("token", "").strip()
            provided = bearer or query_token
            if not provided or not hmac.compare_digest(provided, expected_token):
                return JSONResponse(status_code=401, content={"detail": "Unauthorized."})

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "microphone=(), geolocation=()")
        return response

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
            "nvdec_active": worker._nvdec_active,
            "models": models,
            "inference_pack_ready": {"onnx": ready_onnx, "trt": ready_trt},
            "notifications": notifier.get_status(),
            "frontend_out_mounted": bool(app.state.frontend_out_mounted),
            "uptime_sec": int(time.monotonic() - started_at),
        }

    app.include_router(stream_api.router)
    app.include_router(events_api.router)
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


app = create_app()
