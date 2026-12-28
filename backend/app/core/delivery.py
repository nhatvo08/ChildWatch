"""Durable one-camera queue. School messages are text-only and never follow redirects."""

import asyncio
import ipaddress
import logging
import os
import time
import urllib.request
from datetime import datetime
from urllib.parse import urlsplit

from backend.app.core.db import VN, enqueue, is_open
from backend.app.core.models import EventRecord
from backend.app.api.operations import totals, iso


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def lan_url(url):
    try:
        u = urlsplit(url)
        addr = ipaddress.ip_address(u.hostname or "")
        return (
            u.scheme == "https"
            and not u.username
            and any(
                addr in ipaddress.ip_network(net)
                for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
            )
        )
    except ValueError:
        return False


def deliver(recipient, message, eid):
    topic = {"desk": "URL", "board": "BOARD_URL", "tech": "TECH_URL"}.get(recipient, "USER_" + recipient[5:])
    url = os.getenv("CHILDWATCH_NTFY_" + topic, "")
    if not lan_url(url):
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
            if e.is_demo or e.event_kind == "tamper" or e.shadow_mode or not is_open(e):
                continue
            age = now - row[0]
            if (
                e.level == "RED_CONFIRMED"
                and not e.review.ack_by
                and not e.review.escalated
                and age >= e.review.ack_deadline_sec
            ):
                enqueue(c, e.event_id, "remind", now, "main")
                enqueue(c, e.event_id, "escalate", now, "backup")
                e.review.escalated = True
                c.execute(
                    "UPDATE events SET payload_json=? WHERE event_id=?", (e.model_dump_json(), e.event_id)
                )
                c.execute(
                    "INSERT INTO history VALUES(?,?,?,?,?)",
                    (e.event_id, iso(now), "system", "escalated", "Chuyển dự phòng"),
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
    for job in jobs:
        eid, task, user = job["event_id"], job["task"], job["recipient"]
        with db.tx() as c:
            if not c.execute(
                "SELECT 1 FROM outbox WHERE event_id=? AND task=? AND status='waiting'", (eid, task)
            ).fetchone():
                continue
            if (
                user.startswith("user:")
                and not c.execute(
                    "SELECT 1 FROM accounts WHERE username=? AND enabled AND camera_access AND role='operator'",
                    (user[5:],),
                ).fetchone()
            ):
                user = "desk"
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
        with db.tx() as c:
            c.execute(
                """UPDATE outbox SET status=?,tries=tries+1,due=? WHERE event_id=? AND task=? AND status='waiting'""",
                ("sent" if ok else "waiting", now + min(300, 5 * 2 ** min(job["tries"], 6)), eid, task),
            )
            if ok or job["tries"] == 0:
                c.execute(
                    "INSERT INTO history VALUES(?,?,?,?,?)",
                    (
                        eid,
                        iso(now),
                        "system",
                        "delivered" if ok else "retry",
                        ("Đã chuyển" if ok else "Chưa giao được") + " · " + user + " · " + task,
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
