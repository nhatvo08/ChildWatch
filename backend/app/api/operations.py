"""Duty calendar, event search, and de-identified daily totals for one camera."""

from datetime import date, datetime, timezone, timedelta
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Query
from pydantic import BaseModel, AwareDatetime, Field

from backend.app.core.db import VN, epoch, is_open, validate_event_id
from backend.app.core.models import EventRecord, EventKind, AlertLevel
from backend.app.core.access import operators
from backend.app.core.lan import topic_url, destination

router = APIRouter(prefix="/api/v1")


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


class Shift(BaseModel):
    starts_at: AwareDatetime
    ends_at: AwareDatetime
    primary: str
    backup: str


@router.get("/duty")
def duty(request: Request):
    with request.app.state.db.tx() as c:
        return [
            dict(id=i, starts_at=iso(a), ends_at=iso(b), primary=p, backup=q)
            for i, a, b, p, q in c.execute("SELECT * FROM duty ORDER BY starts")
        ]


@router.get("/duty/channels")
def duty_channels(request: Request):
    names = operators(request)
    desk = bool(topic_url("desk"))
    groups = {}
    channels = {}
    for name in names:
        target = "user:" + name
        direct = bool(topic_url(target))
        route = target if direct else "desk"
        key = destination(route)
        channels[name] = dict(
            route="personal" if direct else "desk" if desk else "missing",
            group=groups.setdefault(key, len(groups) + 1),
        )
    return dict(desk=desk, channels=channels)


@router.post("/duty")
def shift(request: Request, data: Shift):
    a, b = data.starts_at.timestamp(), data.ends_at.timestamp()
    if a >= b or data.primary == data.backup or not {data.primary, data.backup}.issubset(operators(request)):
        raise HTTPException(422, "Cần thời gian hợp lệ và hai người trực khác nhau.")
    with request.app.state.db.tx() as c:
        if c.execute("SELECT 1 FROM duty WHERE starts<? AND ends>?", (b, a)).fetchone():
            raise HTTPException(409, "Trùng ca trực.")
        key = c.execute("INSERT INTO duty VALUES(NULL,?,?,?,?)", (a, b, data.primary, data.backup)).lastrowid
        return dict(id=key, **data.model_dump())


@router.delete("/duty/{key}")
def remove(request: Request, key: int):
    with request.app.state.db.tx() as c:
        if not c.execute("DELETE FROM duty WHERE id=?", (key,)).rowcount:
            raise HTTPException(404)
    return {"ok": True}


class Missed(BaseModel):
    onset_utc: AwareDatetime
    event_kind: Literal["fight", "fall", "bullying_corner"]
    note: str = Field(min_length=1, max_length=500)


@router.post("/events/missed")
def missed(request: Request, data: Missed):
    now = datetime.now(timezone.utc)
    if not now - timedelta(days=30) <= data.onset_utc <= now or not data.note.strip():
        raise HTTPException(422, "Cần ghi chú và thời điểm trong 30 ngày qua.")
    app = request.app.state
    cfg = app.config
    e = EventRecord(
        event_id="MAN-" + uuid4().hex,
        device_id=cfg.device.device_id,
        camera_id=cfg.camera.id,
        zone_type=cfg.camera.zone_type,
        level="YELLOW_REVIEW",
        event_kind=data.event_kind,
        origin="manual",
        environment=app.worker.companion.policy["environment"],
        shadow_mode=cfg.device.shadow_mode,
        message="Giáo viên báo tại " + cfg.camera.name,
        model_version=app.worker.backend.model_version,
        scores=dict(dyad_gcn=0, videomae_small=0, fusion_score=0),
        timestamps=dict(
            onset_utc=data.onset_utc.astimezone(timezone.utc).isoformat(), sent_utc=now.isoformat()
        ),
        review=dict(note=data.note),
        privacy=dict(face_blurred_ratio=0, clip_state="failed"),
    )
    app.db.insert_event(e)
    with app.db.tx() as c:
        c.execute(
            "UPDATE history SET actor=?, detail=? WHERE event_id=?",
            (request.state.user["username"], data.note, e.event_id),
        )
    return e


def events(db):
    with db.tx() as c:
        rows = c.execute("SELECT payload_json FROM events ORDER BY created_epoch DESC").fetchall()
    now = datetime.now(timezone.utc).timestamp()
    for row in rows:
        e = EventRecord.model_validate_json(row[0])
        e.review.overdue = is_open(e) and now - epoch(e.timestamps.sent_utc) >= 86400
        yield e


@router.get("/events/page")
def page(
    request: Request,
    level: AlertLevel | None = None,
    kind: EventKind | None = None,
    state: str = "",
    origin: str = "",
    report: bool = False,
    start: date | None = None,
    end: date | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=200),
):
    db = request.app.state.db
    summary = {
        k: 0
        for k in (
            "pending",
            "acknowledged",
            "uncertain",
            "confirmed_violence",
            "confirmed_entry",
            "false_positive",
            "playful",
            "total",
        )
    }
    total, opened, items = 0, 0, []
    for e in events(db):
        d = datetime.fromtimestamp(epoch(e.timestamps.onset_utc), VN).date()
        if report and (e.is_demo or e.event_kind == "tamper"):
            continue
        if (
            (start and d < start)
            or (end and d > end)
            or (level and level != e.level)
            or (kind and kind != (e.review.verified_kind or e.event_kind))
            or (origin and origin != e.origin)
        ):
            continue
        opened += int(is_open(e))
        summary["total"] += 1
        summary[e.review.review_state] += 1
        if state and state not in (
            e.review.review_state,
            "open" if is_open(e) else "closed",
            "overdue" if e.review.overdue else "",
        ):
            continue
        if offset <= total < offset + limit:
            items.append(e)
        total += 1
    summary.update(
        retention_days=30, feedback_file_exists=(db.db_path.parent / "feedback_labels.jsonl").is_file()
    )
    return dict(
        items=items, total=total, open_count=opened, closed_count=summary["total"] - opened, summary=summary
    )


@router.get("/events/alerts")
def pending_alerts(request: Request):
    """Reconcile missed WebSocket updates without fetching evidence or notes."""
    state = request.app.state
    with state.db.tx() as c:
        rows = c.execute(
            """SELECT event_id, event_kind, onset_utc, json_extract(payload_json,'$.zone.name') zone_name
               FROM events WHERE review_state='pending'
               AND COALESCE(json_extract(payload_json,'$.origin'),'camera')='camera'
               AND COALESCE(json_extract(payload_json,'$.is_demo'),0)=0
               AND (event_kind='tamper' OR (level='RED_CONFIRMED' AND ?=0
                    AND COALESCE(json_extract(payload_json,'$.shadow_mode'),0)=0))
               ORDER BY created_epoch DESC, rowid DESC""", (state.config.device.shadow_mode,)
        ).fetchall()
    return [dict(row) for row in rows]


@router.get("/events/{eid}")
def detail(request: Request, eid: str):
    try:
        e = request.app.state.db.get_event(validate_event_id(eid))
    except ValueError:
        e = None
    if not e:
        raise HTTPException(404)
    e.review.overdue = is_open(e) and (
        datetime.now(timezone.utc).timestamp() - epoch(e.timestamps.sent_utc) >= 86400
    )
    return e


@router.get("/events/{eid}/history")
def history(request: Request, eid: str):
    detail(request, eid)
    with request.app.state.db.tx() as c:
        return [
            dict(row)
            for row in c.execute(
                "SELECT at_utc,actor,action,detail FROM history WHERE event_id=? ORDER BY rowid", (eid,)
            )
        ]


def totals(db, days, today):
    rows = {}
    with db.tx() as c:
        daily = {r["day"]: r for r in c.execute("SELECT * FROM daily")}
    for n in range(days):
        d = str(today - timedelta(days=n))
        row = dict.fromkeys(
            (
                "total",
                "red",
                "yellow",
                "confirmed_violence",
                "confirmed_entry",
                "playful",
                "false_positive",
                "pending",
                "missed",
                "overdue",
                "acked_in_time",
                "ack_due",
                "waiting_ack",
            ),
            0,
        )
        daily_row = daily.get(d)
        row.update(
            day=d,
            limited=daily_row["limited"] if daily_row else 0,
            observed_sec=daily_row["observed"] if daily_row else 0,
            offline_sec=daily_row["offline"] if daily_row else 0,
        )
        rows[d] = row
    for e in events(db):
        d = str(datetime.fromtimestamp(epoch(e.timestamps.onset_utc), VN).date())
        if d not in rows or e.is_demo or e.event_kind == "tamper":
            continue
        row = rows[d]
        r = e.review
        manual = e.origin == "manual"
        row["total"] += 1
        row["pending" if is_open(e) else r.review_state] += 1
        row["overdue"] += int(r.overdue)
        if manual:
            row["missed"] += int(r.review_state == "confirmed_violence")
        elif e.level == "RED_CONFIRMED":
            row["red"] += 1
            row["ack_due"] += int(
                bool(r.ack_at_utc)
                or datetime.now(timezone.utc).timestamp() - epoch(e.timestamps.sent_utc) >= r.ack_deadline_sec
            )
            row["waiting_ack"] += int(not r.ack_at_utc)
            if r.ack_at_utc and 0 <= epoch(r.ack_at_utc) - epoch(e.timestamps.sent_utc) <= r.ack_deadline_sec:
                row["acked_in_time"] += 1
        else:
            row["yellow"] += 1
    return list(rows.values())


def zone_totals(db, days, today):
    groups = {}
    for e in events(db):
        if e.is_demo or not e.zone:
            continue
        day = datetime.fromtimestamp(epoch(e.timestamps.onset_utc), VN).date()
        if not 0 <= (today - day).days < days:
            continue
        g = groups.setdefault(e.zone.name, dict(name=e.zone.name, total=0, confirmed=0,
                                                false_positive=0, linked=0, delays=[]))
        g["total"] += 1
        g["confirmed"] += int(e.review.review_state == "confirmed_entry")
        g["false_positive"] += int(e.review.review_state == "false_positive")
        g["linked"] += int(bool(e.linked_ids))
        if e.review.ack_at_utc:
            g["delays"].append(max(0, epoch(e.review.ack_at_utc) - epoch(e.timestamps.sent_utc)))
    for g in groups.values():
        times = g.pop("delays")
        g["mean_ack_sec"] = round(sum(times) / len(times), 1) if times else None
    return list(groups.values())


@router.get("/reports")
def reports(request: Request, days: int = Query(7, ge=1, le=30)):
    app = request.app.state
    today = datetime.now(VN).date()
    with app.db.tx() as c:
        shadow_days = c.execute(
            "SELECT COUNT(*) FROM daily WHERE shadow>=3600 AND day>=?", (str(today - timedelta(days=29)),)
        ).fetchone()[0]
        waiting = c.execute("SELECT COUNT(*) FROM outbox WHERE status='waiting'").fetchone()[0]
        last = c.execute("SELECT MAX(at_utc) FROM history WHERE action IN ('delivered','retry')").fetchone()[
            0
        ]
    return dict(
        days=days,
        rows=totals(app.db, days, today),
        zones=zone_totals(app.db, days, today),
        shadow_days=shadow_days,
        shadow_mode=app.config.device.shadow_mode,
        model_version=app.worker.backend.model_version,
        waiting_delivery=waiting,
        last_attempt_utc=last,
    )
