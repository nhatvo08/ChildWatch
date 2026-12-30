"""Stream control, MJPEG feed, sample clips list, and WS /ws/live endpoints."""

from __future__ import annotations

import asyncio
import ipaddress
import threading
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
    StreamPrivacyRequest,
    StreamPrivacyResponse,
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


def _env_limit(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _get_upload_semaphore(request: Request) -> asyncio.Semaphore:
    sem = getattr(request.app.state, "_upload_semaphore", None)
    if sem is None:
        sem = asyncio.Semaphore(1)
        request.app.state._upload_semaphore = sem
    return sem


def _ws_live_try_enter(app_state: object, limit: int) -> bool:
    lock = getattr(app_state, "_ws_live_lock", None)
    if lock is None:
        lock = threading.Lock()
        setattr(app_state, "_ws_live_lock", lock)
    with lock:
        current = int(getattr(app_state, "_ws_live_clients", 0))
        if current >= limit:
            return False
        setattr(app_state, "_ws_live_clients", current + 1)
        return True


def _ws_live_leave(app_state: object) -> None:
    lock = getattr(app_state, "_ws_live_lock", None)
    if lock is None:
        return
    with lock:
        current = int(getattr(app_state, "_ws_live_clients", 0))
        setattr(app_state, "_ws_live_clients", max(0, current - 1))


@router.post("/api/v1/stream/start", response_model=StreamStartResponse)
def start_stream(payload: StreamStartRequest, request: Request) -> StreamStartResponse:
    worker = _get_worker(request)
    user = getattr(request.state, "user", None) or {}
    is_admin = user.get("role") == "admin"
    if not payload.anonymize_faces and not is_admin:
        raise HTTPException(403, "Chỉ quản trị viên mới được tắt che mặt xem trực tiếp.")
    if os.getenv("CHILDWATCH_SCHOOL_MODE") == "1" and (
        payload.source_type != "rtsp"
        or payload.source_uri != os.getenv("CHILDWATCH_AUTOSTART_SOURCE_URI", worker.config.camera.rtsp_local)
        or not payload.fall_channel_enabled
        or (not payload.anonymize_faces and not is_admin)
    ):
        raise HTTPException(403, "Chỉ mở nguồn đã đăng ký, luôn bật kênh té ngã và đúng quyền che mặt.")
    try:
        res = worker.start(
            source_type=payload.source_type,
            source_uri=payload.source_uri,
            anonymize_faces=payload.anonymize_faces,
            fall_channel_enabled=payload.fall_channel_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not payload.anonymize_faces:
        actor = user.get("username") or "admin"
        request.app.state.access.log(actor, "stream_privacy", worker.config.camera.id, "anonymize=False")
    return StreamStartResponse(**res)


@router.post("/api/v1/stream/privacy", response_model=StreamPrivacyResponse)
def update_stream_privacy(payload: StreamPrivacyRequest, request: Request) -> StreamPrivacyResponse:
    user = getattr(request.state, "user", None) or {}
    if user.get("role") != "admin" or not user.get("camera_access"):
        raise HTTPException(403, "Chỉ quản trị viên có quyền camera mới được thay đổi chế độ hiển thị trực tiếp.")
    worker = _get_worker(request)
    res = worker.set_live_display_options(
        anonymize_faces=payload.anonymize_faces,
        show_overlay=payload.show_overlay,
    )
    actor = user.get("username") or "admin"
    request.app.state.access.log(
        actor,
        "stream_privacy",
        worker.config.camera.id,
        f"anonymize={res['anonymize_faces']},overlay={res['show_overlay']}",
    )
    return StreamPrivacyResponse(**res)


@router.post("/api/v1/stream/stop", response_model=StreamStopResponse)
def stop_stream(request: Request) -> StreamStopResponse:
    worker = _get_worker(request)
    res = worker.stop()
    return StreamStopResponse(**res)


@router.get("/api/v1/stream/mjpeg")
async def stream_mjpeg(request: Request, max_frames: int | None = None) -> StreamingResponse:
    worker = _get_worker(request)
    max_clients = _env_limit("CHILDWATCH_MAX_MJPEG_CLIENTS", 4)
    if not worker.try_register_mjpeg_client(max_clients):
        raise HTTPException(
            status_code=429,
            detail="Đã đạt giới hạn số người xem trực tiếp đồng thời. Vui lòng đóng bớt thẻ đang mở.",
        )
    keepalive_sec = 1.8

    async def frame_generator() -> AsyncGenerator[bytes, None]:
        sent = 0
        last_sent_seq = -1
        last_send_mono = 0.0
        try:
            while True:
                if await request.is_disconnected():
                    break
                if not request.app.state.access.can_stream(request):
                    return
                if not worker._latest_jpeg_valid:
                    jpg, seq = await asyncio.to_thread(worker.get_latest_jpeg_with_seq)
                else:
                    jpg, seq = worker.get_latest_jpeg_with_seq()
                now_mono = time.monotonic()
                if jpg and (seq != last_sent_seq or (now_mono - last_send_mono) >= keepalive_sec):
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n\r\n" + jpg + b"\r\n"
                    )
                    last_sent_seq = seq
                    last_send_mono = now_mono
                    sent += 1
                    if max_frames is not None and sent >= max_frames:
                        break
                await asyncio.sleep(1.0 / 12.0)
        finally:
            worker.unregister_mjpeg_client()

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_UPLOADS_DIR_BYTES = 500 * 1024 * 1024  # 500 MB


def _enforce_uploads_quota(
    uploads_dir: Path,
    max_bytes: int = MAX_UPLOADS_DIR_BYTES,
    reserve_bytes: int = 0,
    keep_path: Path | None = None,
) -> int:
    """Delete oldest uploaded demo videos (FIFO) so uploads_dir stays within `max_bytes`."""
    if not uploads_dir.is_dir():
        return 0
    entries: list[tuple[Path, float, int]] = []
    for p in uploads_dir.iterdir():
        if not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        entries.append((p, st.st_mtime, st.st_size))
    entries.sort(key=lambda item: item[1])
    total = sum(sz for _, _, sz in entries)
    target_limit = max(0, int(max_bytes) - max(0, int(reserve_bytes)))
    deleted = 0
    for p, _mtime, sz in entries:
        if total <= target_limit:
            break
        if keep_path is not None and p.resolve() == keep_path.resolve():
            continue
        try:
            p.unlink()
            total -= sz
            deleted += 1
        except OSError:
            continue
    return deleted


def _prepare_upload_dir(uploads_dir: Path) -> None:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    _enforce_uploads_quota(uploads_dir, max_bytes=MAX_UPLOADS_DIR_BYTES)


def _probe_video_readable(target: Path) -> bool:
    cap = cv2.VideoCapture(str(target))
    try:
        if not cap.isOpened():
            return False
        ok_read, first_fr = cap.read()
        return bool(ok_read and first_fr is not None)
    finally:
        cap.release()


@router.post("/api/v1/stream/upload", response_model=SampleClipInfo)
async def upload_sample_video(
    request: Request,
    file: UploadFile = File(...),
) -> SampleClipInfo:
    """Upload a local video file safely into runtime/demo_clips/uploads/ for live testing."""
    orig_name = (file.filename or "video.mp4").strip()
    suffix = Path(orig_name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Định dạng video không được hỗ trợ. Vui lòng chọn .mp4, .avi, .mkv, .mov hoặc .webm.",
        )

    upload_sem = _get_upload_semaphore(request)
    if upload_sem.locked():
        await file.close()
        raise HTTPException(
            status_code=409,
            detail="Đang có video khác được tải lên, vui lòng chờ hoàn tất.",
        )
    await upload_sem.acquire()
    target: Path | None = None
    try:
        paths = _get_paths(request)
        uploads_dir = (paths.demo_clips_dir / "uploads").resolve()
        await asyncio.to_thread(_prepare_upload_dir, uploads_dir)

        stem_clean = SAFE_FILENAME_RE.sub("_", Path(orig_name).stem).strip("._-")[:48] or "video"
        ts = int(time.time())
        target = (uploads_dir / f"upload_{ts}_{stem_clean}{suffix}").resolve()
        if not target.is_relative_to(uploads_dir):
            raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")

        total_bytes = 0
        out_fh = await asyncio.to_thread(target.open, "wb")
        write_ok = False
        try:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Tệp video vượt quá giới hạn 200 MB.")
                await asyncio.to_thread(out_fh.write, chunk)
            write_ok = True
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Không thể lưu tệp video tải lên.") from exc
        finally:
            out_fh.close()
            if not write_ok:
                target.unlink(missing_ok=True)

        # Verify video is readable by OpenCV off the event loop before accepting
        readable = await asyncio.to_thread(_probe_video_readable, target)
        if not readable:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Tệp tải lên không phải video hợp lệ hoặc bị hỏng.")

        await asyncio.to_thread(_enforce_uploads_quota, uploads_dir, MAX_UPLOADS_DIR_BYTES, 0, target)

        rel = str(target.relative_to(paths.repo_root)).replace("\\", "/")
        return SampleClipInfo(
            id=target.stem,
            name=orig_name,
            category="upload",
            path=rel,
            size_bytes=total_bytes,
        )
    except HTTPException:
        raise
    except Exception as exc:
        if target is not None:
            target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Không thể xử lý tệp video tải lên.") from exc
    finally:
        await file.close()
        upload_sem.release()


@router.get("/api/v1/stream/samples", response_model=SampleListResponse)
def list_samples(request: Request) -> SampleListResponse:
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
PRIVATE_STALE_SEC = 3.8


def _encode_private_jpeg(frame) -> bytes | None:
    ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return jpeg.tobytes() if ok else None


@router.websocket("/ws/private")
async def private_live(ws: WebSocket):
    access, worker = ws.app.state.access, ws.app.state.worker
    user = access.identify(ws)
    actor = user["username"] if user else "anonymous"
    camera = worker.config.camera.id
    if (not internal_socket(ws) or access.mode != "accounts" or not user
            or user["role"] != "admin" or not user["camera_access"] or not user["clear_live"]):
        await asyncio.to_thread(access.log, actor, "private_denied", camera, "permission")
        await ws.close(code=4403)
        return
    await ws.accept()
    key = object()
    code, reason = 4401, "auth"
    opened = False
    max_private = _env_limit("CHILDWATCH_MAX_PRIVATE_CLIENTS", 1)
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
        with worker._frame_lock:
            if len(worker.private_clients) >= max_private:
                code, reason = 4429, "limit"
                return
            worker.private_clients.add(key)
        await asyncio.to_thread(access.log, actor, "private_start", camera, data.reason.strip())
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
                running = worker._running
            with worker._frame_lock:
                if key not in worker.private_clients or not running:
                    break
                frame = worker.private_frame
                cached_ts = worker._private_jpeg_ts
                cached_bytes = worker._private_jpeg_bytes
            if time.perf_counter() - last > PRIVATE_STALE_SEC:
                reason = "stale"
                break
            if frame and frame[0] > last:
                frame_ts = frame[0]
                last = frame_ts
                if cached_bytes is not None and cached_ts == frame_ts:
                    jpeg_bytes = cached_bytes
                else:
                    jpeg_bytes = await asyncio.to_thread(_encode_private_jpeg, frame[1])
                    if jpeg_bytes:
                        with worker._frame_lock:
                            if worker.private_clients and worker.private_frame and worker.private_frame[0] == frame_ts:
                                worker._private_jpeg_ts = frame_ts
                                worker._private_jpeg_bytes = jpeg_bytes
                with worker._frame_lock:
                    still_client = key in worker.private_clients
                if not jpeg_bytes or access.identify(ws) != user or not still_client:
                    break
                await asyncio.wait_for(ws.send_bytes(jpeg_bytes), timeout=1)
                del jpeg_bytes, frame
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
        with worker._frame_lock:
            worker.private_clients.discard(key)
            if not worker.private_clients:
                worker.private_frame = None
                worker._private_jpeg_ts = 0.0
                worker._private_jpeg_bytes = None
        await asyncio.to_thread(access.log, actor, "private_stop" if opened else "private_denied", camera, reason)
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await ws.close(code=code)


@router.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    access = websocket.app.state.access
    if not access.can_stream(websocket):
        await websocket.close(code=1008)
        return
    max_live = _env_limit("CHILDWATCH_MAX_WS_LIVE_CLIENTS", 10)
    if not _ws_live_try_enter(websocket.app.state, max_live):
        await websocket.close(code=1013)
        return
    await websocket.accept()
    worker: CameraPipelineWorker = websocket.app.state.worker
    try:
        while True:
            if not access.can_stream(websocket):
                await websocket.close(code=1008)
                return
            payload = worker.get_telemetry_json_cached()
            await websocket.send_text(payload)
            active = worker._running and worker._scene_state != "hibernate"
            await asyncio.sleep(0.25 if active else 0.60)
    except WebSocketDisconnect:
        return
    except Exception:
        return
    finally:
        _ws_live_leave(websocket.app.state)
