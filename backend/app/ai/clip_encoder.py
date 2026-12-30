"""Low-priority asynchronous H.264 MP4 clip encoder for ChildWatch (Full Config A).

Encodes browser-playable H.264 (yuv420p + faststart) clips on a background
worker with lowered OS priority so Tier 0-3 inference is never blocked.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.db import EventDatabase

_FFMPEG_SYNC_CACHE_LOCK = threading.Lock()
_FFMPEG_SYNC_FLAG_CACHE: dict[str, str] = {}
_FFMPEG_MAJOR_RE = re.compile(rb"version\s+[nN]?(\d+)")


def _resolve_ffmpeg_exe() -> str | None:
    """Locate bundled imageio-ffmpeg or system ffmpeg binary for browser-playable H.264 MP4."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _parse_ffmpeg_sync_flag(version_line: bytes) -> str:
    """Return '-vsync' for FFmpeg < 6 (older JetPack builds) and '-fps_mode' for FFmpeg >= 6."""
    match = _FFMPEG_MAJOR_RE.search(version_line)
    if match and int(match.group(1)) < 6:
        return "-vsync"
    return "-fps_mode"


def _detect_ffmpeg_sync_flag(ffmpeg_exe: str) -> str:
    """Detect and cache FFmpeg VFR sync flag once per executable path."""
    with _FFMPEG_SYNC_CACHE_LOCK:
        cached = _FFMPEG_SYNC_FLAG_CACHE.get(ffmpeg_exe)
        if cached is not None:
            return cached
    flag = "-fps_mode"
    try:
        out = subprocess.check_output([ffmpeg_exe, "-version"], timeout=4)
        first_line = out.splitlines()[0] if out else b""
        flag = _parse_ffmpeg_sync_flag(first_line)
    except Exception:
        flag = "-fps_mode"
    with _FFMPEG_SYNC_CACHE_LOCK:
        _FFMPEG_SYNC_FLAG_CACHE[ffmpeg_exe] = flag
    return flag


def _build_vfr_timestamp_expr(pts: list[int], lo: int, hi: int) -> str:
    """Build a balanced binary-tree FFmpeg setpts expression (logarithmic parser depth)."""
    if hi - lo == 1:
        return str(pts[lo])
    mid = (lo + hi) // 2
    left = _build_vfr_timestamp_expr(pts, lo, mid)
    right = _build_vfr_timestamp_expr(pts, mid, hi)
    return f"if(lt(N,{mid}),{left},{right})"


def _encode_mp4_worker(
    frames: list[np.ndarray],
    output_path: Path,
    fps: float,
    event_id: str,
    db: EventDatabase,
    on_updated: Any | None = None,
    full: bool = True,
    timing: dict[str, Any] | None = None,
) -> None:
    """Background low-priority worker encoding browser-playable H.264 (yuv420p + faststart) MP4."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not frames:
            updated = db.update_clip_state(event_id, "failed", None)
            if on_updated and updated is not None:
                on_updated(updated)
            return

        h, w = frames[0].shape[:2]
        # Ensure even dimensions required by yuv420p H.264
        ew = w - (w % 2)
        eh = h - (h % 2)
        safe_fps = max(1.0, float(fps))
        ffmpeg_exe = _resolve_ffmpeg_exe()
        encoded_ok = False

        if ffmpeg_exe:
            vfr: list[str] = []
            last_ms = 1
            if timing:
                # Preserve real frame spacing through 1 -> 12 FPS transitions without duplication.
                pts = timing["pts"]
                last_ms = max(1, round(len(frames) / safe_fps * 1000) - pts[-1])
                steps = _build_vfr_timestamp_expr(pts, 0, len(pts))
                sync = _detect_ffmpeg_sync_flag(ffmpeg_exe)
                vfr = ["-vf", f"settb=1/1000,setpts='{steps}'", sync, "vfr", "-enc_time_base", "1:1000"]

            cmd = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{ew}x{eh}",
                "-r",
                f"1000/{last_ms}" if timing else f"{safe_fps:.5f}",
                "-i",
                "-",
                "-an",
                *vfr,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "2",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
            else:
                cmd = ["nice", "-n", "15", *cmd]

            proc = subprocess.Popen(cmd, **popen_kwargs)
            assert proc.stdin is not None
            try:
                for fr in frames:
                    crop = fr[:eh, :ew]
                    proc.stdin.write(np.ascontiguousarray(crop).tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            encoded_ok = proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 256

        if not encoded_ok and not timing:
            # Fallback to OpenCV avc1 -> mp4v when FFmpeg is unavailable for CFR clips
            for codec in ("avc1", "mp4v"):
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), safe_fps, (ew, eh))
                if not writer.isOpened():
                    writer.release()
                    continue
                for fr in frames:
                    writer.write(fr[:eh, :ew])
                writer.release()
                if output_path.is_file() and output_path.stat().st_size > 256:
                    encoded_ok = True
                    break

        if encoded_ok:
            updated = db.update_clip_state(
                event_id,
                "ready" if full else "partial",
                f"/api/v1/events/{event_id}/clip",
                round(len(frames) / safe_fps, 3),
                timing,
            )
        else:
            updated = db.update_clip_state(event_id, "failed", None)
        if on_updated and updated is not None:
            on_updated(updated)
    except Exception:
        try:
            updated = db.update_clip_state(event_id, "failed", None)
            if on_updated and updated is not None:
                on_updated(updated)
        except Exception:
            pass
