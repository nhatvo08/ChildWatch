"""One-camera governance and local adaptation endpoints, restricted to camera admins."""

import asyncio
import logging
import os
import re
import socket
import subprocess
import time
from datetime import datetime
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Request, HTTPException, Response
from pydantic import BaseModel, Field

from backend.app.ai.dyad_tracker import DyadTracker
from backend.app.core.adaptation import get, put, fit, readiness
from backend.app.core.db import VN
from backend.app.api.operations import events

router = APIRouter(prefix="/api/v1/camera")


class Revision(BaseModel):
    environment: str | None = None
    version: int | None = None


class Restricted(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    name: str = Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$")
    points: list[tuple[float, float]] = Field(min_length=3, max_length=32)
    enabled: bool = True


class Geometry(Revision):
    restricted: list[Restricted] = Field(default_factory=list, max_length=12)
    polygons: list[list[tuple[float, float]]] = Field(default_factory=list, max_length=12)
    points: list[tuple[float, float]] = Field(default_factory=list, max_length=4)
    width_m: float = Field(default=3, gt=0.1, le=100)
    depth_m: float = Field(default=4, gt=0.1, le=100)


class Policy(BaseModel):
    consent: bool
    reference: str = Field(max_length=150)
    minimum: int = Field(ge=0, le=500)
    move: bool = False


class Decision(BaseModel):
    action: Literal["train", "approve", "rollback", "reset", "quiet", "live", "attest", "reject"]
    reason: str = Field(min_length=3, max_length=200)
    day: str = ""
    expected_trial: str | None = None
    expected_active: str | None = None


def tracker(cfg, g):
    w, h = cfg.pipeline.input_size
    for shape in g.polygons + ([g.points] if g.points else []):
        pts = np.float32(shape)
        if (
            not 3 <= len(shape) <= 32
            or not np.isfinite(pts).all()
            or np.any(pts < 0)
            or np.any(pts > [w, h])
            or not cv2.isContourConvex(pts)
            or cv2.contourArea(pts) < 50
            or cv2.contourArea(pts) >= 0.95 * w * h
            and shape in g.polygons
        ):
            raise HTTPException(
                422, "Chọn đa giác lồi, không tự cắt, nằm trong ảnh và không che toàn màn hình."
            )
    ids, names = set(), set()
    shapes = [np.float32(p) for p in g.polygons]
    for z in g.restricted:
        z.name = z.name.strip()
        if not z.name or z.name.casefold() in names or z.id in ids:
            raise HTTPException(422, "Tên và mã vùng cấm phải riêng biệt.")
        ids.add(z.id)
        names.add(z.name.casefold())
        pts = np.float32(np.array(z.points) * (w, h))
        if (not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts > [w,h])
                or not cv2.isContourConvex(pts) or cv2.contourArea(pts) < 50
                or len(cv2.convexHull(pts)) != len(pts)
                or abs(cv2.contourArea(pts) - cv2.contourArea(cv2.convexHull(pts))) > .01):
            raise HTTPException(422, "Vùng cấm cần đa giác lồi trong hình, không tự cắt.")
        for other in shapes:
            if (cv2.intersectConvexConvex(pts, other)[0] > 0
                    or any(cv2.pointPolygonTest(other, tuple(map(float, pt)), False) >= 0 for pt in pts)
                    or any(cv2.pointPolygonTest(pts, tuple(map(float, pt)), False) >= 0 for pt in other)):
                raise HTTPException(422, "Vùng cấm không được chạm hoặc chồng vùng khác.")
        shapes.append(pts)
    matrix = None
    if g.points:
        if len(g.points) != 4:
            raise HTTPException(422, "Hiệu chuẩn cần bốn điểm theo thứ tự.")
        matrix = cv2.getPerspectiveTransform(
            np.float32(g.points), np.float32([[0, 0], [g.width_m, 0], [g.width_m, g.depth_m], [0, g.depth_m]])
        )
    return DyadTracker(
        fps=cfg.camera.fps,
        window_sec=cfg.pipeline.window_sec,
        top_k_pairs=cfg.pipeline.top_k_pairs,
        exclude_polygons=g.polygons,
        homography_matrix=matrix,
    )


def initialize(app):
    with app.db.tx() as c:
        app.geometry = Geometry.model_validate(
            get(
                c,
                "geometry",
                dict(polygons=app.zone_mask.exclude_polygons, **(app.zone_mask.homography_points or {})),
            )
        )
        app.worker.dyad_tracker = tracker(app.config, app.geometry)
        app.worker.restricted = app.geometry.restricted
        app.worker._rebuild_motion_masks()
        app.config.device.shadow_mode = get(c, "quiet", app.config.device.shadow_mode)
        if os.getenv("CHILDWATCH_SCHOOL_MODE") == "1" and not get(c, "approved_live"):
            app.config.device.shadow_mode = True


def field_review(app, c):
    env = app.worker.companion.policy["environment"]
    days = [
        r[0]
        for r in c.execute(
            """SELECT day FROM observations WHERE version='school'
            AND environment=? AND seconds>=3600 ORDER BY day DESC""",
            (env,),
        )
        if get(c, "school:" + env + r[0])
    ][:14]
    false, pending, missed = 0, 0, 0
    for e in events(app.db):
        if e.is_demo or e.event_kind == "tamper":
            continue
        day = str(datetime.fromisoformat(e.timestamps.onset_utc.replace("Z", "+00:00")).astimezone(VN).date())
        if day not in days or e.environment != env:
            continue
        if e.origin == "manual" or (e.shadow_mode and e.level == "RED_CONFIRMED"):
            false += int(e.origin == "camera" and e.review.review_state in ("false_positive", "playful"))
            pending += int(e.review.review_state in ("pending","uncertain","acknowledged"))
            missed += int(e.origin == "manual" and e.review.review_state == "confirmed_violence")
    return dict(
        days=days,
        false_red=false,
        pending=pending,
        missed=missed,
        ready=len(days) == 14 and false <= 8 and pending == 0 and missed == 0,
    )


@router.get("")
def status(request: Request):
    app = request.app.state
    cp = app.worker.companion
    rows, excluded = cp.rows()
    with app.db.tx() as c:
        cp.invalidate(c)
        pending = [
            dict(r)
            for r in c.execute(
                """SELECT id,features,at,
            CASE WHEN EXISTS(SELECT 1 FROM sample_images i WHERE i.id=samples.id)
                THEN '/api/v1/camera/normal/' || id || '/thumbnail' END AS thumbnail
            FROM samples WHERE environment=?
            AND label='pending' ORDER BY at DESC LIMIT 20""",
                (cp.policy["environment"],),
            )
        ]
        previous = get(c, "previous", [])
        return dict(
            readiness=readiness(rows, cp.policy["minimum"]),
            previous_version=(previous[-1]["id"] if previous else "default") if cp.active else None,
            geometry=app.geometry.model_dump(exclude={"environment","version"}),
            geometry_meta=get(c, "geometry_meta", dict(environment=cp.policy["environment"],
                version=0, actor="", at=0, can_restore=False)),
            policy=cp.policy,
            active=cp.active,
            trial=cp.trial,
            compare=cp.compare(c, rows),
            field=field_review(app, c),
            profile=cp.profile,
            pending=pending,
            rows=rows,
            excluded=excluded,
            withdrawn=get(c, "withdrawn"),
            purge=get(c, "purge"),
            decision=get(c, "decision"),
            quiet=app.config.device.shadow_mode,
            training_available=(app.paths.repo_root / "training/scripts/train_fusion.py").is_file()
            and os.getenv("CHILDWATCH_SCHOOL_MODE") != "1",
            shifted=app.worker.observations.shifted,
        )


@router.get("/snapshot")
def snapshot(request: Request):
    worker = request.app.state.worker
    if not worker._running or not worker.last_frame_utc or not worker._tamper_ok:
        raise HTTPException(409, "Chưa có ảnh camera.")
    jpg = worker.get_latest_blurred_jpeg()
    if not jpg:
        raise HTTPException(409, "Chưa có ảnh camera.")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/geometry")
def geometry(request: Request, data: Geometry):
    return save_geometry(request, data, data)


@router.post("/geometry/restore")
def restore(request: Request, data: Revision):
    return save_geometry(request, data, None)


def save_geometry(request, revision, data):
    app = request.app.state
    with app.db.tx() as c:
        if app.worker._running:
            raise HTTPException(409, "Dừng camera để lưu vùng đã vẽ.")
        env = app.worker.companion.policy["environment"]
        version = get(c, "geometry_meta", {}).get("version", 0)
        if (revision.environment not in (None, env) or revision.version not in (None, version)
                or ((data is None or data.restricted or app.geometry.restricted)
                    and (revision.environment != env or revision.version != version))):
            raise HTTPException(409, "Cấu hình đã đổi. Hãy lấy lại bản mới.")
        if data is None:
            prev = get(c, "geometry_previous")
            if prev is None:
                raise HTTPException(409, "Không có bản trước cho góc này.")
            data = Geometry.model_validate(prev)
        new = tracker(app.config, data)
        put(c, "geometry_previous", app.geometry.model_dump(exclude={"environment","version"}))
        payload = data.model_dump(exclude={"environment","version"})
        put(c, "geometry", payload)
        put(c, "geometry_meta", dict(environment=env, version=version+1, can_restore=True,
            actor=request.state.user["username"], at=time.time()))
        app.geometry = data
        app.worker.restricted = data.restricted
        app.worker.dyad_tracker = new
        app.worker._rebuild_motion_masks()
    return payload


@router.post("/policy")
def policy(request: Request, data: Policy):
    app = request.app.state
    cp = app.worker.companion
    if data.consent and not data.reference.strip():
        raise HTTPException(422, "Cần mã văn bản cho phép học từ hình ảnh đã bảo vệ.")
    if data.move and app.worker._running:
        raise HTTPException(409, "Dừng nguồn hình trước khi đổi góc.")
    with app.db.tx() as c:
        env = cp.policy["environment"]
        if not data.consent:
            c.execute("DELETE FROM samples")
        if data.move:
            from uuid import uuid4

            env = uuid4().hex[:12]
            app.geometry = Geometry()
            app.worker.restricted = []
            c.execute("DELETE FROM settings WHERE key IN ('geometry_previous','geometry_meta')")
            app.worker.dyad_tracker = tracker(app.config, app.geometry)
            app.worker._rebuild_motion_masks()
            put(c, "geometry", app.geometry.model_dump())
            put(c, "approved_live", False)
            if os.getenv("CHILDWATCH_SCHOOL_MODE") == "1":
                app.config.device.shadow_mode = True
                put(c, "quiet", True)
        cp.policy = dict(
            environment=env, consent=data.consent, reference=data.reference.strip(), minimum=data.minimum
        )
        cp.last = 0
        cp.scene = None
        put(c, "policy", cp.policy)
        cp.invalidate(c)
        cp.refresh(c)
    cp.db._sync_feedback_jsonl()
    return cp.policy


@router.get("/normal/{sample}/thumbnail")
def thumbnail(request: Request, sample: str):
    cp = request.app.state.worker.companion
    with cp.db.tx() as c:
        row = c.execute("""SELECT jpeg FROM sample_images JOIN samples USING(id)
            WHERE id=? AND environment=? AND label='pending' AND at>=?""",
            (sample, cp.policy["environment"], time.time()-30*86400)).fetchone()
        if not cp.policy["consent"] or not row:
            raise HTTPException(404, "Ảnh không còn khả dụng.")
        return Response(row[0], media_type="image/jpeg", headers={"Cache-Control":"no-store"})


@router.post("/normal/{sample}")
def normal(request: Request, sample: str, accept: bool):
    cp = request.app.state.worker.companion
    with cp.db.tx() as c:
        changed = c.execute(
            """UPDATE samples SET label=?,reviewer=? WHERE id=? AND environment=? AND label='pending'""",
            (
                "normal" if accept else "excluded",
                request.state.user["username"],
                sample,
                cp.policy["environment"],
            ),
        )
        if not changed.rowcount:
            raise HTTPException(409, "Mẫu không còn chờ duyệt.")
        c.execute("DELETE FROM sample_images WHERE id=?", (sample,))
        cp.refresh(c)
    return {"ok": True}


@router.post("/decision")
def decision(request: Request, data: Decision):
    app = request.app.state
    cp = app.worker.companion
    action = data.action
    if not data.reason.strip():
        raise HTTPException(422, "Cần lý do hoặc mã văn bản.")
    rows = cp.rows()[0] if action in ("approve", "train") else []
    with app.db.tx() as c:
        cp.invalidate(c)
        env = cp.policy["environment"]
        previous = get(c, "previous", [])
        for key, current in (("expected_trial",cp.trial),("expected_active",cp.active)):
            if key in data.model_fields_set and getattr(data,key) != (current["id"] if current else None):
                raise HTTPException(409, "Phiên bản đã thay đổi. Hãy tải lại trước khi quyết định.")
        if action == "approve" and cp.trial:
            evidence = {r["id"]: r["version"] for r in rows}
            if any(evidence.get(key) != version for key, version in cp.trial["sources"].items()):
                raise HTTPException(409, "Bằng chứng đã thay đổi, cần đánh giá lại.")
        if action == "train":
            if not cp.policy["consent"] or app.worker.observations.shifted:
                raise HTTPException(409, "Chưa có quyền học hoặc góc nhìn thay đổi.")
            if cp.trial:
                raise HTTPException(409, "Cần kết thúc bản thử hiện tại.")
            try:
                cp.trial = fit(rows, cp.policy["minimum"], cp.active, env)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        elif action == "approve":
            if app.worker.observations.shifted or not cp.compare(c, rows).get("can_publish"):
                raise HTTPException(409, "Chưa đủ 7 ngày quan sát và kết quả đối chiếu tốt hơn.")
            if cp.active:
                previous.append(cp.active)
            if any(
                r["id"] not in cp.trial["sources"] and r["y"] and r["at"] <= cp.trial["created"] for r in rows
            ):
                raise HTTPException(409, "Có kết luận bổ sung, cần đánh giá lại.")
            cp.active, cp.trial = cp.trial, None
        elif action == "reject":
            cp.trial = None
        elif action in ("reset", "rollback"):
            cp.active = previous.pop() if previous and action == "rollback" else None
            cp.trial = None
        elif action == "attest":
            if not c.execute(
                """SELECT 1 FROM observations WHERE day=? AND environment=?
                AND version='school' AND seconds>=3600""",
                (data.day, env),
            ).fetchone():
                raise HTTPException(409, "Ngày đã chọn chưa đủ một giờ quan sát im lặng.")
            put(c, "school:" + env + data.day, data.reason)
        else:
            if action == "live" and not field_review(app, c)["ready"]:
                raise HTTPException(409, "Chưa đạt đối chiếu 14 ngày học.")
            app.config.device.shadow_mode = action == "quiet"
            put(c, "quiet", app.config.device.shadow_mode)
            put(c, "approved_live", action == "live")
            if action == "quiet":
                c.execute("UPDATE outbox SET status='cancelled' WHERE task!='technical' AND status='waiting'")
        put(c, "previous", previous[-2:])
        put(c, "trial", cp.trial)
        put(c, "active", cp.active)
        record = dict(
            action=action,
            reason=data.reason,
            at=time.time(),
            actor=request.state.user["username"],
            version=cp.active["id"] if cp.active else "default",
        )
        put(c, "decision", record)
        put(c, "decisions", (get(c, "decisions", []) + [record])[-100:])
    return record


def clock_offset():
    try:
        text = subprocess.check_output(
            ["chronyc", "tracking"], timeout=2, text=True, stderr=subprocess.DEVNULL
        )
        match = re.search(r"System time\s*:\s*([\d.]+) seconds (slow|fast)", text)
        if match and re.search(r"Leap status\s*:\s*Normal", text):
            return round(float(match[1]) * (1000 if match[2] == "fast" else -1000))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def tick(app, seconds):
    worker = app.worker
    worker._offset_ms = clock_offset()
    now = time.time()
    day = str(datetime.now(VN).date())
    cp = worker.companion
    with app.db.tx() as c:
        put(c, "heartbeat", now)
        cp.invalidate(c)
        cp.refresh(c)
        if (worker._running or worker._unexpected_stop) and worker._source_type != "video_file":
            valid = bool(
                worker._running
                and worker._tamper_ok
                and worker.last_frame_utc
                and 0
                <= now - datetime.fromisoformat(worker.last_frame_utc.replace("Z", "+00:00")).timestamp()
                < 5
            )
            quiet = app.config.device.shadow_mode
            c.execute(
                """INSERT INTO daily(day,observed,offline,shadow) VALUES(?,?,?,?)
              ON CONFLICT(day) DO UPDATE SET observed=observed+excluded.observed,
              offline=offline+excluded.offline, shadow=shadow+excluded.shadow""",
                (day, seconds * valid, seconds * (not valid), seconds * (valid and quiet)),
            )
            versions = ["school"] if quiet else []
            if cp.trial:
                versions.append(cp.trial["id"])
            for version in versions:
                if valid:
                    c.execute(
                        """INSERT INTO observations VALUES(?,?,?,?) ON CONFLICT(day,environment,version)
                        DO UPDATE SET seconds=seconds+excluded.seconds""",
                        (day, cp.policy["environment"], version, seconds),
                    )
    address = os.getenv("NOTIFY_SOCKET")
    if (
        address
        and not worker._unexpected_stop
        and (not worker._running or time.monotonic() - worker.last_progress < 45)
    ):
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"WATCHDOG=1", address.replace("@", "\0", 1) if address.startswith("@") else address)


def prepare_trial(app):
    """Only prepare a new comparison after previously unseen, reviewed evidence arrives."""
    cp = app.worker.companion
    if not cp.policy["consent"] or not cp.policy["minimum"] or cp.trial or app.worker.observations.shifted:
        return
    with app.db.tx() as c:
        key = (
            cp.policy["environment"]
            + ":"
            + str(cp.policy["minimum"])
            + ":"
            + str(
                c.execute(
                    """SELECT MAX(json_extract(payload_json,'$.review.reviewed_at_utc')) FROM events JOIN samples
            ON samples.id=events.event_id WHERE samples.environment=? AND clip_state='ready' AND training_label IS NOT NULL""",
                    (cp.policy["environment"],),
                ).fetchone()[0]
            )
        )
        if get(c, "last_prepared") == key:
            return
    rows, _ = cp.rows()
    with app.db.tx() as c:
        if cp.trial or not cp.policy["consent"] or not key.startswith(cp.policy["environment"] + ":"):
            return
        try:
            cp.trial = fit(rows, cp.policy["minimum"], cp.active, cp.policy["environment"])
        except ValueError:
            put(c, "last_prepared", key)
            return
        put(c, "last_prepared", key)
        put(c, "trial", cp.trial)
        cp.invalidate(c)


async def monitor(app):
    while True:
        await asyncio.sleep(30)
        try:
            await asyncio.to_thread(tick, app, 30)
            await asyncio.to_thread(prepare_trial, app)
        except Exception:
            logging.exception("Camera heartbeat failed")
