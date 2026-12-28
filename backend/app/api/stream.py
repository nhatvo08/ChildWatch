"""Stream control, MJPEG feed, sample clips list, and WS /ws/live endpoints."""

from __future__ import annotations

import asyncio
import ipaddress
from contextlib import suppress
from pydantic import BaseModel, Field, SecretStr
from backend.app.core.access import Login
import json
import os
import re
import time
from pathlib import Path
from typing import AsyncGenerator

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from backend.app.ai.pipeline import VIDEO_SUFFIXES, CameraPipelineWorker
from backend.app.core.config import RuntimePaths
from backend.app.core.models import (
    SampleClipInfo,
    SampleListResponse,
    StreamStartRequest,
    StreamStartResponse,
    StreamStopResponse,
)

router = APIRouter(tags=["stream"])


def _get_worker(request: Request) -> CameraPipelineWorker:
    return request.app.state.worker


def _get_paths(request: Request) -> RuntimePaths:
    return request.app.state.paths


def _infer_sample_category(filename: str) -> str:
    lower = filename.lower()
    if "fall" in lower or "nga" in lower:
        return "fall"
    if "play" in lower or "non" in lower or "airtlab" in lower:
        return "playful"
    if "fight" in lower or "viol" in lower:
        return "fight"
    return "sample"


@router.post("/api/v1/stream/start", response_model=StreamStartResponse)
async def start_stream(payload: StreamStartRequest, request: Request) -> StreamStartResponse:
    worker = _get_worker(request)
    if os.getenv("CHILDWATCH_SCHOOL_MODE") == "1" and (
        payload.source_type != "rtsp"
        or payload.source_uri != os.getenv("CHILDWATCH_AUTOSTART_SOURCE_URI", worker.config.camera.rtsp_local)
        or not payload.fall_channel_enabled
    ):
        raise HTTPException(403, "Chỉ mở nguồn đã đăng ký và luôn bật kênh té ngã.")
    try:
        res = worker.start(
            source_type=payload.source_type,
            source_uri=payload.source_uri,
            anonymize_faces=payload.anonymize_faces,
            fall_channel_enabled=payload.fall_channel_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamStartResponse(**res)


@router.post("/api/v1/stream/stop", response_model=StreamStopResponse)
async def stop_stream(request: Request) -> StreamStopResponse:
    worker = _get_worker(request)
    res = worker.stop()
    return StreamStopResponse(**res)


@router.get("/api/v1/stream/mjpeg")
async def stream_mjpeg(request: Request, max_frames: int | None = None) -> StreamingResponse:
    worker = _get_worker(request)

    async def frame_generator() -> AsyncGenerator[bytes, None]:
        sent = 0
        while True:
            if await request.is_disconnected():
                break
            if not request.app.state.access.can_stream(request):
                return
            jpg = worker.get_latest_jpeg()
            if jpg:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n\r\n" + jpg + b"\r\n"
                )
                sent += 1
                if max_frames is not None and sent >= max_frames:
                    break
            await asyncio.sleep(1.0 / 12.0)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB


@router.post("/api/v1/stream/upload", response_model=SampleClipInfo)
async def upload_sample_video(
    request: Request,
    file: UploadFile = File(...),
) -> SampleClipInfo:
    """Upload a local video file safely into runtime/demo_clips/uploads/ for live testing."""
    orig_name = (file.filename or "video.mp4").strip()
    suffix = Path(orig_name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Định dạng video không được hỗ trợ. Vui lòng chọn .mp4, .avi, .mkv, .mov hoặc .webm.",
        )

    paths = _get_paths(request)
    uploads_dir = (paths.demo_clips_dir / "uploads").resolve()
    uploads_dir.mkdir(parents=True, exist_ok=True)

    stem_clean = SAFE_FILENAME_RE.sub("_", Path(orig_name).stem).strip("._-")[:48] or "video"
    ts = int(time.time())
    target = (uploads_dir / f"upload_{ts}_{stem_clean}{suffix}").resolve()
    if not target.is_relative_to(uploads_dir):
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")

    total_bytes = 0
    try:
        with target.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Tệp video vượt quá giới hạn 200 MB.")
                out_fh.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Không thể lưu tệp video tải lên.") from exc
    finally:
        await file.close()

    # Verify video is readable by OpenCV before accepting
    cap = cv2.VideoCapture(str(target))
    ok_open = cap.isOpened()
    ok_read, first_fr = cap.read() if ok_open else (False, None)
    cap.release()
    if not ok_open or not ok_read or first_fr is None:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Tệp tải lên không phải video hợp lệ hoặc bị hỏng.")

    rel = str(target.relative_to(paths.repo_root)).replace("\\", "/")
    return SampleClipInfo(
        id=target.stem,
        name=orig_name,
        category="upload",
        path=rel,
        size_bytes=total_bytes,
    )


@router.get("/api/v1/stream/samples", response_model=SampleListResponse)
async def list_samples(request: Request) -> SampleListResponse:
    paths = _get_paths(request)
    samples: list[SampleClipInfo] = []
    seen_paths: set[str] = set()

    uploads_dir = paths.demo_clips_dir / "uploads"
    if uploads_dir.is_dir():
        for p in sorted(uploads_dir.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
                rel = str(p.relative_to(paths.repo_root)).replace("\\", "/")
                seen_paths.add(rel)
                samples.append(
                    SampleClipInfo(
                        id=p.stem,
                        name=p.name,
                        category="upload",
                        path=rel,
                        size_bytes=p.stat().st_size,
                    )
                )

    if paths.demo_clips_dir.is_dir():
        for p in sorted(paths.demo_clips_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
                rel = str(p.relative_to(paths.repo_root)).replace("\\", "/")
                seen_paths.add(rel)
                samples.append(
                    SampleClipInfo(
                        id=p.stem,
                        name=p.name,
                        category=_infer_sample_category(p.name),
                        path=rel,
                        size_bytes=p.stat().st_size,
                    )
                )

    # Also expose up to 6 locked_test samples from dataset_manifest.json if present
    manifest_path = paths.datasets_dir / "dataset_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            test_clips = [c for c in manifest.get("clips", []) if c.get("split") == "locked_test"][:6]
            for clip in test_clips:
                rel = str(clip.get("relative_path", "")).replace("\\", "/")
                if not rel or rel in seen_paths:
                    continue
                full = (paths.repo_root / rel).resolve()
                if full.is_relative_to(paths.repo_root) and full.is_file():
                    seen_paths.add(rel)
                    samples.append(
                        SampleClipInfo(
                            id=str(clip.get("clip_id", full.stem)),
                            name=full.name,
                            category=str(clip.get("category", "sample")),
                            path=rel,
                            size_bytes=full.stat().st_size,
                        )
                    )
        except Exception:
            pass

    return SampleListResponse(samples=samples)


class PrivateRequest(BaseModel):
    reason: str = Field(min_length=5, max_length=160, pattern=r"^[^\x00-\x1f]+$")
    password: SecretStr = Field(max_length=256)
    otp: str = Field(pattern=r"^[0-9]{6}$")


def internal_socket(ws):
    if ws.url.scheme != "wss" or not ws.client or ws.headers.get("origin") != "https://" + ws.headers["host"]:
        return False
    try:
        addr = ipaddress.ip_address(ws.client.host)
    except ValueError:
        return False
    return addr.is_loopback or any(addr in ipaddress.ip_network(net) for net in (
        "10.0.0.0/8", "192.168.0.0/16", "172.16.0.0/12", "fc00::/7"
    ))


PRIVATE_SECONDS = 300


@router.websocket("/ws/private")
async def private_live(ws: WebSocket):
    access, worker = ws.app.state.access, ws.app.state.worker
    user = access.identify(ws)
    actor = user["username"] if user else "anonymous"
    camera = worker.config.camera.id
    if (not internal_socket(ws) or access.mode != "accounts" or not user
            or user["role"] != "admin" or not user["camera_access"] or not user["clear_live"]):
        access.log(actor, "private_denied", camera, "permission")
        await ws.close(code=4403)
        return
    await ws.accept()
    key = object()
    code, reason = 4401, "auth"
    opened = False
    try:
        data = PrivateRequest.model_validate(await asyncio.wait_for(ws.receive_json(), 10))
        if len(data.reason.strip()) < 5:
            raise ValueError()
        credentials = Login(username=actor, password=data.password, otp=data.otp)
        await asyncio.to_thread(access.login, ws, credentials, recheck=True)
        code, reason = 4409, "source"
        with worker._lock:
            if not worker._running or worker._source_type not in ("rtsp", "webcam"):
                return
            worker.private_clients.add(key)
        access.log(actor, "private_start", camera, data.reason.strip())
        opened = True
        del credentials, data
        last = time.perf_counter()
        deadline = time.monotonic() + PRIVATE_SECONDS
        await ws.send_json({"expires_at": time.time() + PRIVATE_SECONDS})
        while True:
            if time.monotonic() >= deadline:
                code, reason = 4408, "expired"
                break
            if access.identify(ws) != user:
                code, reason = 4403, "revoked"
                break
            with worker._lock:
                if key not in worker.private_clients or not worker._running:
                    break
                frame = worker.private_frame
            if time.perf_counter() - last > 3:
                reason = "stale"
                break
            if frame and frame[0] > last:
                last = frame[0]
                ok, jpeg = cv2.imencode(".jpg", frame[1], [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok or access.identify(ws) != user or key not in worker.private_clients:
                    break
                await asyncio.wait_for(ws.send_bytes(jpeg.tobytes()), timeout=1)
                del jpeg, frame
            try:
                event = await asyncio.wait_for(ws.receive(), timeout=.07)
            except asyncio.TimeoutError:
                continue
            detail = event.get("reason")
            reason = detail if detail in ("manual","hidden","navigation","offline","expired","timeout") else "disconnect"
            code = 1000
            break
    except (HTTPException, ValueError, KeyError):
        reason = "auth"
    except (WebSocketDisconnect, OSError, asyncio.TimeoutError):
        reason = "disconnect"
    finally:
        with worker._lock:
            worker.private_clients.discard(key)
            if not worker.private_clients:
                worker.private_frame = None
        access.log(actor, "private_stop" if opened else "private_denied", camera, reason)
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await ws.close(code=code)


@router.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    access = websocket.app.state.access
    if not access.can_stream(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    worker: CameraPipelineWorker = websocket.app.state.worker
    try:
        while True:
            if not access.can_stream(websocket):
                await websocket.close(code=1008)
                return
            telemetry = worker.get_telemetry()
            await websocket.send_text(telemetry.model_dump_json())
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return
    except Exception:
        return
