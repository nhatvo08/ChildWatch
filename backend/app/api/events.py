"""Events listing, blurred keyframe/clip media serving, and teacher review API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from backend.app.core.db import EventDatabase, validate_event_id
from backend.app.core.models import AlertLevel, EventRecord, EventReviewRequest

router = APIRouter(prefix="/api/v1/events", tags=["events"])


def _get_db(request: Request) -> EventDatabase:
    return request.app.state.db


@router.get("", response_model=list[EventRecord])
async def list_events(
    request: Request,
    level: AlertLevel | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[EventRecord]:
    db = _get_db(request)
    return db.list_events(level=level, limit=limit)


@router.get("/summary")
async def get_events_summary(request: Request) -> dict[str, object]:
    db = _get_db(request)
    return db.get_review_summary()


@router.get("/{event_id}/keyframe/{idx}")
async def get_event_keyframe(event_id: str, idx: int, request: Request) -> Response:
    if idx not in (0, 1, 2):
        raise HTTPException(status_code=400, detail="Keyframe index must be 0, 1, or 2.")
    try:
        safe_id = validate_event_id(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid event_id.") from exc

    db = _get_db(request)
    event = db.get_event(safe_id)
    if event is None or not event.privacy.protected_media:
        raise HTTPException(status_code=404, detail="Event not found.")

    kf_path = (db.event_media_dir(safe_id) / f"kf_{idx}.jpg").resolve()
    if not kf_path.is_relative_to(db.media_root) or not kf_path.is_file():
        raise HTTPException(status_code=404, detail="Keyframe not found.")

    data = kf_path.read_bytes()
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/{event_id}/clip")
async def get_event_clip(event_id: str, request: Request) -> FileResponse:
    try:
        safe_id = validate_event_id(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid event_id.") from exc

    db = _get_db(request)
    event = db.get_event(safe_id)
    if event is None or not event.privacy.protected_media:
        raise HTTPException(status_code=404, detail="Event not found.")
    if event.privacy.clip_state == "building_async":
        raise HTTPException(status_code=409, detail="Clip is still encoding asynchronously.")
    if event.privacy.clip_state not in ("ready", "partial"):
        raise HTTPException(status_code=404, detail="Clip is not available.")

    clip_path = (db.event_media_dir(safe_id) / "clip.mp4").resolve()
    if not clip_path.is_relative_to(db.media_root) or not clip_path.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found.")

    with db.tx() as c:
        from datetime import datetime, timezone

        c.execute(
            "INSERT INTO history VALUES(?,?,?,?,?)",
            (
                safe_id,
                datetime.now(timezone.utc).isoformat(),
                request.state.user["username"],
                "clip",
                "Mở clip",
            ),
        )
    return FileResponse(
        path=str(clip_path),
        media_type="video/mp4",
        filename=f"{safe_id}.mp4",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/{event_id}/review", response_model=EventRecord)
async def review_event(
    event_id: str,
    payload: EventReviewRequest,
    request: Request,
) -> EventRecord:
    try:
        safe_id = validate_event_id(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid event_id.") from exc

    db = _get_db(request)
    try:
        updated = db.update_review(
            safe_id,
            payload.review_state,
            payload.note,
            request.state.user["username"],
            payload.verified_kind,
            payload.related,
            request.state.user["role"] == "admin",
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Event not found.")
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.sync_event_update(updated)
        with db.tx() as c:
            worker.companion.invalidate(c)
    return updated
