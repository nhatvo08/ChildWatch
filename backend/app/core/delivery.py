"""Durable one-camera queue. School messages are text-only and never follow redirects."""

import asyncio
import logging
import os
import time
import urllib.request
from datetime import datetime
from backend.app.core.lan import destination, lan_url, resolve_recipient, topic_url

from backend.app.core.db import VN, enqueue, is_open
from backend.app.core.models import EventRecord
from backend.app.api.operations import totals, iso


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def deliver(recipient, message, eid):
    url = topic_url(recipient)
    if not url:
        return False
    headers = {"Content-Type": "text/plain; charset=utf-8", "Priority": "default" if not eid else "high"}
    token = os.getenv("CHILDWATCH_NTFY_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    base = os.getenv("CHILDWATCH_PUBLIC_URL", "").rstrip("/")
    if eid and lan_url(base):
        headers["Click"] = base + "/events/?id=" + eid
    req = urllib.request.Request(url, data=message.encode(), headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=3) as res:
            return 200 <= res.status < 300
    except (ValueError, OSError):
        return False


def schedule(db, now, quiet=False):
    local = datetime.fromtimestamp(now, VN)
    with db.tx() as c:
        if quiet:
            c.execute("UPDATE outbox SET status='cancelled' WHERE task!='technical' AND status='waiting'")
            return
        for row in c.execute(
            """SELECT created_epoch,payload_json FROM events
            WHERE review_state IN ('pending','acknowledged','uncertain') AND created_epoch<=?""",
            (now - 60,),
        ).fetchall():
            e = EventRecord.model_validate_json(row[1])
            if e.origin != "camera" or e.is_demo or e.event_kind == "tamper" or e.shadow_mode or not is_open(e):
                continue
            age = now - row[0]
            if (
                e.level == "RED_CONFIRMED"
                and not e.review.ack_by
                and not e.review.escalated
                and age >= e.review.ack_deadline_sec
            ):
                if not c.execute(
                    "SELECT 1 FROM outbox WHERE event_id=? AND task='remind'", (e.event_id,)
                ).fetchone():
                    enqueue(c, e.event_id, "remind", now, "main")
                    enqueue(c, e.event_id, "escalate", now, "backup")
                    routes = {
                        task: resolve_recipient(c, recipient)
                        for task, recipient in c.execute(
                            "SELECT task,recipient FROM outbox WHERE event_id=? AND task IN ('remind','escalate')",
                            (e.event_id,),
                        )
                    }
                    distinct = destination(routes["remind"]) != destination(routes["escalate"])
                    if not distinct:
                        c.execute("DELETE FROM outbox WHERE event_id=? AND task='escalate'", (e.event_id,))
                    else:
                        e.review.escalated = True
                        c.execute("UPDATE events SET payload_json=? WHERE event_id=?",
                                  (e.model_dump_json(), e.event_id))
                    c.execute(
                        "INSERT INTO history VALUES(?,?,?,?,?)",
                        (e.event_id, iso(now), "system", "escalated" if distinct else "reminder",
                         "Đã xếp hàng chuyển dự phòng" if distinct else "Nhắc một lần vì trùng kênh nhận"),
                    )
            if age >= 86400:
                enqueue(c, e.event_id, "review", now, "backup")
        if local.hour >= 17:
            enqueue(c, "DAY-" + str(local.date()), "digest", now, "board")


def flush(db, now, send=deliver):
    with db.tx() as c:
        jobs = c.execute(
            "SELECT * FROM outbox WHERE status='waiting' AND due<=? ORDER BY created,rowid LIMIT 20", (now,)
        ).fetchall()
    sent_alerts = set()
    for job in jobs:
        eid, task, user = job["event_id"], job["task"], job["recipient"]
        with db.tx() as c:
            if not c.execute(
                "SELECT 1 FROM outbox WHERE event_id=? AND task=? AND status='waiting'", (eid, task)
            ).fetchone():
                continue
            requested = user
            user = resolve_recipient(c, requested)
            if requested != user and not job["tries"]:
                c.execute("INSERT INTO history VALUES(?,?,?,?,?)",
                          (eid, iso(now), "system", "fallback", "Kênh cá nhân chưa khả dụng, chuyển bàn trực"))
            # Recheck after account revocation or a service restart with changed routes.
            if task in ("remind", "escalate"):
                earlier = c.execute(
                    "SELECT task,recipient,status FROM outbox WHERE event_id=? AND task IN ('alert','remind')",
                    (eid,),
                ).fetchall()
                duplicate = any(
                    destination(resolve_recipient(c, name) if status == "waiting" else name) == destination(user)
                    for prev, name, status in earlier
                    if (prev == "remind" and task == "escalate" and status != "cancelled")
                    or (prev == "alert" and status == "waiting")
                )
                if duplicate or (eid, destination(user)) in sent_alerts:
                    c.execute("UPDATE outbox SET status='cancelled' WHERE event_id=? AND task=?", (eid, task))
                    continue
        if task == "digest":
            day = datetime.fromisoformat(eid[4:]).date()
            r = totals(db, 1, day)[0]
            with db.tx() as c:
                old = c.execute(
                    """SELECT COUNT(*) FROM events WHERE created_epoch<=? AND event_kind!='tamper'
                           AND review_state IN ('pending','acknowledged','uncertain')
                           AND json_extract(payload_json,'$.is_demo') IS NOT 1""",
                    (now - 604800,),
                ).fetchone()[0]
            msg = (
                f"{day} · Đỏ {r['red']} · Vàng {r['yellow']} · Giới hạn {r['limited']} · "
                f"Vào vùng cấm đã xác nhận {r['confirmed_entry']} · Xác nhận sự cố {r['confirmed_violence']} · Nhầm {r['false_positive']} · Bỏ sót {r['missed']} · "
                f"Chờ {r['pending']} · Tồn 7 ngày {old} · Có hình {r['observed_sec']}s · Mất hình {r['offline_sec']}s"
            )
        else:
            e = db.get_event(eid)
            if not e:
                continue
            msg = f"{e.message} · {e.timestamps.onset_utc} · {eid}"
            msg = {"remind": "Nhắc nhận · ", "escalate": "Dự phòng · ", "review": "Quá hạn · "}.get(
                task, ""
            ) + msg
        if job["tries"]:
            msg = "Gửi bù · " + msg
        ok = send(user, msg, eid if task != "digest" else "")
        if ok and task == "alert":
            sent_alerts.add((eid, destination(user)))
        with db.tx() as c:
            c.execute(
                """UPDATE outbox SET status=?,tries=tries+1,due=?,recipient=? WHERE event_id=? AND task=? AND status='waiting'""",
                ("sent" if ok else "waiting", now + min(300, 5 * 2 ** min(job["tries"], 6)), user if ok else requested, eid, task),
            )
            if ok or job["tries"] == 0:
                c.execute(
                    "INSERT INTO history VALUES(?,?,?,?,?)",
                    (
                        eid,
                        iso(now),
                        "system",
                        "delivered" if ok else "retry",
                        ("Máy chủ đã nhận tin" if ok else "Chưa giao được") + " · " + user + " · " + task,
                    ),
                )


async def relay(db, config=None):
    while True:
        try:
            now = time.time()
            await asyncio.to_thread(schedule, db, now, config.device.shadow_mode if config else False)
            await asyncio.to_thread(flush, db, now)
        except Exception:
            logging.exception("Delivery loop failed")
        await asyncio.sleep(1)
