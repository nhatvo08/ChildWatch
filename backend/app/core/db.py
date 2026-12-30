"""Offline SQLite event queue (runtime/events_queue.db) with 30-day auto-purge.

Uses 100% parameterized SQLite queries, WAL journaling, and strict event_id
allowlist validation to prevent SQL injection and path traversal.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from backend.app.core.models import ClipState, EventRecord

EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
DISK_WARN_PCT = 75.0
DISK_CLEANUP_PCT = 85.0
DISK_CRITICAL_PCT = 92.0
DISK_WARN_COOLDOWN_SEC = 6 * 3600


def disk_usage_percent(path: Path) -> float:
    """Return used disk percentage [0.0, 100.0] for the filesystem containing `path`."""
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(str(target))
    if usage.total <= 0:
        return 0.0
    return (float(usage.used) / float(usage.total)) * 100.0

REVIEW_TO_TRAINING_LABEL: dict[str, str | None] = {
    "confirmed_violence": "fight",
    "playful": "non_fight_playful",
    "false_positive": "false_positive",
    "acknowledged": None,
}


def resolve_training_label(review_state: str, event_kind: str) -> str | None:
    if event_kind == "restricted_entry":
        return None
    if review_state == "confirmed_violence":
        if event_kind == "fall":
            return "fall"
        if event_kind == "bullying_corner":
            return "bullying_corner"
        return "fight"
    return REVIEW_TO_TRAINING_LABEL.get(review_state)


def validate_event_id(event_id: str) -> str:
    """Validate event_id strictly against safe identifier pattern."""
    if not EVENT_ID_RE.match(event_id):
        raise ValueError("Invalid event_id format.")
    return event_id


class EventDatabase:
    """Thread-safe SQLite store for events >= 24h offline retention & 30d auto-purge."""

    def __init__(self, db_path: Path, media_root: Path) -> None:
        self.db_path = db_path.resolve()
        self.media_root = media_root.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._disk_usage_fn: Callable[[Path], float] = disk_usage_percent
        self._init_schema()

    @contextmanager
    def tx(self):
        with self._lock, closing(self._connect()) as conn, conn:
            yield conn

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            av_row = conn.execute("PRAGMA auto_vacuum;").fetchone()
            if not av_row or int(av_row[0]) != 2:
                conn.execute("PRAGMA auto_vacuum = INCREMENTAL;")
                conn.execute("VACUUM;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    level TEXT NOT NULL,
                    event_kind TEXT NOT NULL,
                    onset_utc TEXT NOT NULL,
                    sent_utc TEXT NOT NULL,
                    review_state TEXT NOT NULL,
                    training_label TEXT,
                    review_note TEXT NOT NULL DEFAULT '',
                    clip_state TEXT NOT NULL,
                    clip_url TEXT,
                    payload_json TEXT NOT NULL,
                    created_epoch REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_created_epoch ON events (created_epoch DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_level ON events (level)")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS history(event_id TEXT, at_utc TEXT, actor TEXT, action TEXT, detail TEXT);
                CREATE INDEX IF NOT EXISTS by_event ON history(event_id);
                CREATE TABLE IF NOT EXISTS duty(id INTEGER PRIMARY KEY, starts REAL, ends REAL, main TEXT, backup TEXT);
                CREATE TABLE IF NOT EXISTS outbox(event_id TEXT, task TEXT, recipient TEXT, created REAL,
                  due REAL, tries INTEGER DEFAULT 0, status TEXT DEFAULT 'waiting', PRIMARY KEY(event_id,task));
                CREATE TABLE IF NOT EXISTS daily(day TEXT PRIMARY KEY, limited INTEGER DEFAULT 0,
                  observed INTEGER DEFAULT 0, offline INTEGER DEFAULT 0, shadow INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
                CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, environment TEXT, at REAL,
                  features TEXT, label TEXT, reviewer TEXT);
                CREATE TABLE IF NOT EXISTS sample_images(id TEXT PRIMARY KEY, jpeg BLOB NOT NULL);
                CREATE TRIGGER IF NOT EXISTS delete_preview AFTER DELETE ON samples
                    BEGIN DELETE FROM sample_images WHERE id=OLD.id; END;
            """)
            conn.commit()

    def event_media_dir(self, event_id: str) -> Path:
        safe_id = validate_event_id(event_id)
        target = (self.media_root / safe_id).resolve()
        if not target.is_relative_to(self.media_root):
            raise ValueError("Invalid event media directory.")
        return target

    def insert_event(self, event: EventRecord, created_epoch: float | None = None) -> EventRecord:
        validate_event_id(event.event_id)
        ts = time.time() if created_epoch is None else float(created_epoch)
        payload = event.model_dump_json()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, level, event_kind, onset_utc, sent_utc,
                    review_state, training_label, review_note,
                    clip_state, clip_url, payload_json, created_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.level,
                    event.event_kind,
                    event.timestamps.onset_utc,
                    event.timestamps.sent_utc,
                    event.review.review_state,
                    event.review.training_label,
                    event.review.note,
                    event.privacy.clip_state,
                    event.privacy.clip_url,
                    payload,
                    ts,
                ),
            )
            conn.execute(
                "INSERT INTO history VALUES(?,?,?,?,?)",
                (
                    event.event_id,
                    event.timestamps.sent_utc,
                    event.review.ack_by or "system",
                    "created",
                    event.origin,
                ),
            )
            if not event.is_demo and event.origin == "camera":
                if event.event_kind == "tamper":
                    enqueue(conn, event.event_id, "technical", ts, "tech")
                elif event.level == "RED_CONFIRMED" and not event.shadow_mode:
                    enqueue(conn, event.event_id, "alert", ts, "main")
            conn.commit()
        return event

    def get_event(self, event_id: str) -> EventRecord | None:
        validate_event_id(event_id)
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload_json FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        if row is None:
            return None
        return EventRecord.model_validate_json(row["payload_json"])

    def list_events(self, level: str | None = None, limit: int = 50) -> list[EventRecord]:
        capped_limit = max(1, min(200, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            if level:
                rows = conn.execute(
                    """
                    SELECT payload_json FROM events
                    WHERE level = ?
                    ORDER BY created_epoch DESC
                    LIMIT ?
                    """,
                    (level, capped_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT payload_json FROM events
                    ORDER BY created_epoch DESC
                    LIMIT ?
                    """,
                    (capped_limit,),
                ).fetchall()
        return [EventRecord.model_validate_json(r["payload_json"]) for r in rows]

    def update_visit(self, eid, count, stamp):
        with self.tx() as c:
            e = self.get_event(eid)
            if not e or not e.zone:
                return None
            e.zone.count = count
            if not count:
                e.zone.exited_utc = stamp
            c.execute("UPDATE events SET payload_json=? WHERE event_id=?", (e.model_dump_json(), eid))
            c.execute("INSERT INTO history VALUES(?,?,?,?,?)",
                      (eid, stamp, "system", "zone_count" if count else "zone_exit", f"{count} người"))
            return e

    def link_visits(self, incident, ids):
        with self.tx() as c:
            current = self.get_event(incident.event_id)
            for eid in ids:
                other = self.get_event(eid)
                if not other or not other.zone:
                    continue
                for a,b in ((other,current),(current,other)):
                    a.linked_ids.append(b.event_id)
                    c.execute("UPDATE events SET payload_json=? WHERE event_id=?", (a.model_dump_json(), a.event_id))
                    c.execute("INSERT INTO history VALUES(?,?,?,?,?)",
                              (a.event_id, current.timestamps.sent_utc, "system", "zone_link", b.event_id))
            incident.linked_ids = current.linked_ids

    def update_review(
        self, event_id, review_state, note="", actor="admin", verified_kind=None, related=False, admin=False
    ):
        validate_event_id(event_id)
        with self.tx() as conn:
            record = self.get_event(event_id)
            if not record:
                return None
            r = record.review
            before = r.review_state
            stamp = datetime.now(timezone.utc).isoformat()
            if record.event_kind == "tamper" and review_state != "acknowledged":
                raise ValueError("Lỗi camera chỉ được tiếp nhận kỹ thuật.")
            if record.event_kind == "restricted_entry":
                if review_state not in ("confirmed_entry", "false_positive", "acknowledged", "uncertain"):
                    raise ValueError("Không dùng nhãn bạo lực cho vùng cấm.")
            elif review_state == "confirmed_entry":
                raise ValueError("Chỉ dùng cho vùng cấm.")
            if verified_kind == "tamper" or (verified_kind and review_state != "confirmed_violence"):
                raise ValueError("Loại xác minh không phù hợp.")
            if not is_open(record) and (
                not admin
                or not note.strip()
                or actor == r.reviewed_by
                or related
                or review_state == "acknowledged"
            ):
                raise ValueError("Sửa kết luận cần quản trị viên độc lập và lý do.")
            if related:
                review_state = "uncertain"
                r.related_by = actor
            if review_state == "acknowledged" and r.ack_by:
                return record
            if actor == r.related_by and review_state not in ("uncertain", "acknowledged"):
                raise ValueError("Cần người duyệt độc lập.")
            if not r.ack_by:
                r.ack_by, r.ack_at_utc = actor, stamp
            r.review_state = review_state
            r.verified_kind = (
                (verified_kind or record.event_kind) if review_state == "confirmed_violence" else None
            )
            r.training_label = resolve_training_label(review_state, r.verified_kind or record.event_kind)
            r.note = note.strip()
            if review_state != "acknowledged":
                r.reviewed_by, r.reviewed_at_utc = actor, stamp
            r.overdue = is_open(record) and time.time() - epoch(record.timestamps.sent_utc) >= 86400
            conn.execute(
                "UPDATE events SET review_state=?, training_label=?, review_note=?, payload_json=? WHERE event_id=?",
                (review_state, r.training_label, r.note, record.model_dump_json(), event_id),
            )
            conn.execute(
                "INSERT INTO history VALUES(?,?,?,?,?)",
                (
                    event_id,
                    stamp,
                    actor,
                    review_state,
                    f"{before} → {review_state} {r.verified_kind or ''} {r.note}".strip(),
                ),
            )
            conn.execute(
                "UPDATE outbox SET status='cancelled' WHERE event_id=? AND status='waiting' AND task<>'review'",
                (event_id,),
            )
            if not is_open(record):
                conn.execute(
                    "UPDATE outbox SET status='cancelled' WHERE event_id=? AND status='waiting'", (event_id,)
                )
        self._sync_feedback_jsonl()
        return record

    def _sync_feedback_jsonl(self):
        path = self.db_path.parent / "feedback_labels.jsonl"
        with self.tx() as conn:
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as out:
                for row in conn.execute("""SELECT payload_json FROM events JOIN samples ON samples.id=events.event_id
                    WHERE training_label IS NOT NULL AND clip_state='ready' AND
                    samples.environment=(SELECT json_extract(value,'$.environment') FROM settings WHERE key='policy')
                    AND (SELECT json_extract(value,'$.consent') FROM settings WHERE key='policy')=1"""):
                    e = EventRecord.model_validate_json(row[0])
                    if eligible(self, e):
                        print(
                            json.dumps(
                                dict(
                                    event_id=e.event_id,
                                    training_label=e.review.training_label,
                                    environment=e.environment,
                                    onset_utc=e.timestamps.onset_utc,
                                )
                            ),
                            file=out,
                        )
            tmp.replace(path)

    def next_sequence_for_prefix(self, prefix: str) -> int:
        """Return next unused integer sequence suffix for a given event_id prefix (survives restarts)."""
        like_pattern = f"{prefix}%"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT event_id FROM events WHERE event_id LIKE ?",
                (like_pattern,),
            ).fetchall()
        max_seq = 0
        for row in rows:
            eid = str(row["event_id"])
            suffix = eid[len(prefix) :]
            if suffix.isdigit():
                max_seq = max(max_seq, int(suffix))
        return max_seq + 1

    def get_review_summary(self) -> dict[str, Any]:
        """Return aggregated counts of reviewed events stored locally on disk."""
        counts: dict[str, int] = {
            "total": 0,
            "pending": 0,
            "confirmed_violence": 0,
            "confirmed_entry": 0,
            "playful": 0,
            "false_positive": 0,
            "acknowledged": 0,
            "uncertain": 0,
        }
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT review_state, COUNT(*) AS cnt FROM events GROUP BY review_state"
            ).fetchall()
        for r in rows:
            st = str(r["review_state"])
            cnt = int(r["cnt"])
            counts["total"] += cnt
            if st in counts:
                counts[st] = cnt
        feedback_path = self.db_path.parent / "feedback_labels.jsonl"
        return {
            **counts,
            "feedback_file_exists": feedback_path.is_file(),
            "retention_days": 30,
        }

    def update_clip_state(
        self,
        event_id: str,
        clip_state: ClipState,
        clip_url: str | None,
        duration: float | None = None,
        timing: dict | None = None,
        clip_reason: str | None = None,
    ) -> EventRecord | None:
        validate_event_id(event_id)
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload_json FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None:
                return None
            record = EventRecord.model_validate_json(row["payload_json"])
            record.privacy.clip_state = clip_state
            record.privacy.clip_url = clip_url
            if duration is not None or clip_state != "purged":
                record.privacy.clip_duration_sec = duration
            record.privacy.clip_reason = (
                clip_reason
                if clip_reason is not None
                else {
                    "partial": "Thiếu hình trước hoặc sau sự việc.",
                    "failed": "Không thể tạo clip.",
                    "purged": "Đã tự động xóa clip để giải phóng dung lượng ổ đĩa.",
                }.get(clip_state)
            )
            if timing:
                p = record.privacy
                t = epoch(record.timestamps.onset_utc)
                p.clip_start_utc = datetime.fromtimestamp(t + timing["start"], timezone.utc).isoformat()
                p.clip_end_utc = datetime.fromtimestamp(t + timing["end"], timezone.utc).isoformat()
                p.clip_before_sec = timing["clip_before_sec"]
                p.clip_after_sec = timing["clip_after_sec"]
                p.clip_gaps_sec = timing["clip_gaps_sec"]
                if clip_state == "partial":
                    p.clip_reason = (f"Có {duration:g}/15 giây · thiếu {max(0, 8-p.clip_before_sec):.2f} giây trước, "
                                     f"{max(0, 7-p.clip_after_sec):.2f} giây sau · {len(p.clip_gaps_sec)} khoảng mất hình.")
            conn.execute(
                """
                UPDATE events
                SET clip_state = ?, clip_url = ?, payload_json = ?
                WHERE event_id = ?
                """,
                (
                    clip_state,
                    clip_url,
                    record.model_dump_json(),
                    event_id,
                ),
            )
            conn.commit()
        if record.review.training_label:
            self._sync_feedback_jsonl()
        return record

    def purge_expired(self, days=30, now_epoch=None):
        cutoff = (time.time() if now_epoch is None else now_epoch) - min(days, 30) * 86400
        done, errors = 0, 0
        with self.tx() as c:
            for row in c.execute("SELECT event_id FROM events WHERE created_epoch<?", (cutoff,)).fetchall():
                eid = row[0]
                try:
                    folder = self.event_media_dir(eid)
                    if folder.is_dir():
                        shutil.rmtree(folder)
                except (OSError, ValueError):
                    errors += 1
                    c.execute("INSERT OR IGNORE INTO settings VALUES(?,?)", ("cleanup:" + eid, "retry"))
                c.execute("DELETE FROM history WHERE event_id=?", (eid,))
                c.execute("DELETE FROM outbox WHERE event_id=?", (eid,))
                c.execute("DELETE FROM samples WHERE id=?", (eid,))
                c.execute("DELETE FROM events WHERE event_id=?", (eid,))
                done += 1
            for row in c.execute("SELECT key FROM settings WHERE key LIKE 'cleanup:%'").fetchall():
                try:
                    folder = self.event_media_dir(row[0][8:])
                    if folder.is_dir():
                        shutil.rmtree(folder)
                    c.execute("DELETE FROM settings WHERE key=?", (row[0],))
                except (OSError, ValueError):
                    errors += 1
            uploads = self.db_path.parent / "demo_clips" / "uploads"
            for path in uploads.glob("upload_*"):
                try:
                    if path.is_file() and path.stat().st_mtime < cutoff:
                        path.unlink()
                except OSError:
                    errors += 1
            c.execute("DELETE FROM samples WHERE at<?", (cutoff,))
            c.execute(
                "DELETE FROM history WHERE event_id IN (SELECT event_id FROM outbox WHERE created<?)",
                (cutoff,),
            )
            c.execute("DELETE FROM outbox WHERE created<?", (cutoff,))
            c.execute("DELETE FROM duty WHERE ends<?", (cutoff,))
            c.execute(
                "INSERT OR REPLACE INTO settings VALUES('purge',?)",
                (json.dumps(dict(deleted=done, errors=errors, at=time.time())),),
            )
        self._sync_feedback_jsonl()
        self.reclaim_sqlite_space(200)
        return done

    def reclaim_sqlite_space(self, pages: int = 200) -> None:
        """Incrementally reclaim freed SQLite pages and truncate WAL file."""
        page_count = max(1, int(pages))
        with self._lock, closing(self._connect()) as conn:
            conn.execute(f"PRAGMA incremental_vacuum({page_count});")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def _media_dir_size_bytes(self) -> int:
        total = 0
        if not self.media_root.is_dir():
            return 0
        for p in self.media_root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
        return total

    def is_disk_critical(self, critical_pct: float = DISK_CRITICAL_PCT) -> bool:
        """Return True when disk usage reaches the fail-safe threshold (>= 92%)."""
        try:
            return float(self._disk_usage_fn(self.media_root)) >= float(critical_pct)
        except OSError:
            return False

    def guard_disk_space(
        self,
        *,
        warn_pct: float = DISK_WARN_PCT,
        cleanup_pct: float = DISK_CLEANUP_PCT,
        critical_pct: float = DISK_CRITICAL_PCT,
        media_quota_mb: float | None = None,
        warn_cooldown_sec: float = DISK_WARN_COOLDOWN_SEC,
        disk_usage_fn: Callable[[Path], float] | None = None,
        alert_callback: Callable[[str], Any] | None = None,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Enforce 75%/85%/92% NVMe disk watermarks with safe FIFO cleanup keeping keyframes & DB rows."""
        usage_fn = disk_usage_fn or self._disk_usage_fn
        now = time.time() if now_epoch is None else float(now_epoch)
        pct = float(usage_fn(self.media_root))

        if media_quota_mb is None:
            raw_quota = os.getenv("CHILDWATCH_EVENTS_QUOTA_MB", "").strip()
            if raw_quota:
                try:
                    media_quota_mb = float(raw_quota)
                except ValueError:
                    media_quota_mb = None

        media_bytes = self._media_dir_size_bytes() if media_quota_mb else 0
        quota_exceeded = bool(media_quota_mb and media_bytes > media_quota_mb * 1024 * 1024)

        warned = False
        cleaned_uploads = 0
        purged_demo = 0
        purged_closed_clips = 0
        purged_yellow_clips = 0

        if pct >= warn_pct or quota_exceeded:
            with self.tx() as c:
                row = c.execute("SELECT value FROM settings WHERE key='disk_warn_last_at'").fetchone()
                last_warn = float(json.loads(row[0])) if row else 0.0
                if last_warn == 0.0 or (now - last_warn) >= warn_cooldown_sec:
                    c.execute("INSERT OR REPLACE INTO settings VALUES('disk_warn_last_at',?)", (json.dumps(now),))
                    warned = True
            if warned:
                msg = f"Cảnh báo dung lượng ổ đĩa thiết bị: đã dùng {pct:.1f}%."
                if quota_exceeded and media_quota_mb:
                    msg += f" Thư mục sự kiện vượt hạn mức {media_quota_mb:.0f} MB."
                logging.warning(msg)
                if alert_callback is not None:
                    try:
                        alert_callback(msg)
                    except Exception:
                        logging.exception("Disk warning callback failed")

        if pct >= cleanup_pct:
            # Priority 1: oldest files in runtime/demo_clips/uploads/ and media of is_demo events
            uploads_dir = self.db_path.parent / "demo_clips" / "uploads"
            if uploads_dir.is_dir():
                upload_entries: list[tuple[Path, float]] = []
                for p in uploads_dir.iterdir():
                    if not p.is_file():
                        continue
                    try:
                        upload_entries.append((p, p.stat().st_mtime))
                    except OSError:
                        continue
                upload_entries.sort(key=lambda item: item[1])
                for path, _mtime in upload_entries:
                    if pct < warn_pct:
                        break
                    try:
                        path.unlink()
                        cleaned_uploads += 1
                    except OSError:
                        continue
                    pct = float(usage_fn(self.media_root))

            if pct >= warn_pct:
                with self.tx() as c:
                    demo_rows = c.execute(
                        """SELECT event_id, payload_json FROM events
                        WHERE json_extract(payload_json, '$.is_demo') = 1
                        ORDER BY created_epoch ASC"""
                    ).fetchall()
                for row in demo_rows:
                    if pct < warn_pct:
                        break
                    eid = str(row["event_id"])
                    try:
                        folder = self.event_media_dir(eid)
                        removed_any = False
                        if folder.is_dir():
                            for item in folder.iterdir():
                                if item.is_file():
                                    item.unlink(missing_ok=True)
                                    removed_any = True
                        if removed_any:
                            self.update_clip_state(
                                eid,
                                "purged",
                                None,
                                clip_reason="Tự động xóa dữ liệu thử nghiệm để giải phóng ổ đĩa.",
                            )
                            purged_demo += 1
                            pct = float(usage_fn(self.media_root))
                    except (OSError, ValueError):
                        continue

            # Priority 2: oldest closed events' clip.mp4 only (KEEP 3 keyframes & SQLite row)
            if pct >= warn_pct:
                with self.tx() as c:
                    clip_rows = c.execute(
                        """SELECT event_id, payload_json FROM events
                        WHERE clip_state IN ('ready', 'partial')
                        ORDER BY created_epoch ASC"""
                    ).fetchall()
                for row in clip_rows:
                    if pct < warn_pct:
                        break
                    e = EventRecord.model_validate_json(row["payload_json"])
                    if is_open(e):
                        continue
                    try:
                        clip_path = self.event_media_dir(e.event_id) / "clip.mp4"
                        if clip_path.is_file():
                            clip_path.unlink()
                            self.update_clip_state(
                                e.event_id,
                                "purged",
                                None,
                                clip_reason="Tự động xóa clip đã đóng để giải phóng ổ đĩa.",
                            )
                            purged_closed_clips += 1
                            pct = float(usage_fn(self.media_root))
                    except (OSError, ValueError):
                        continue

            # Priority 3: only if still >= cleanup_pct (>85%), delete oldest open YELLOW_REVIEW clip.mp4
            # (keeps 3 keyframes & SQLite row; preserves open RED_CONFIRMED clips at highest priority)
            if pct >= cleanup_pct:
                with self.tx() as c:
                    yellow_rows = c.execute(
                        """SELECT event_id, payload_json FROM events
                        WHERE level = 'YELLOW_REVIEW' AND clip_state IN ('ready', 'partial')
                        ORDER BY created_epoch ASC"""
                    ).fetchall()
                for row in yellow_rows:
                    if pct < warn_pct:
                        break
                    e = EventRecord.model_validate_json(row["payload_json"])
                    if not is_open(e):
                        continue
                    try:
                        clip_path = self.event_media_dir(e.event_id) / "clip.mp4"
                        if clip_path.is_file():
                            clip_path.unlink()
                            self.update_clip_state(
                                e.event_id,
                                "purged",
                                None,
                                clip_reason="Tự động xóa clip mức chú ý để bảo vệ ổ đĩa.",
                            )
                            purged_yellow_clips += 1
                            pct = float(usage_fn(self.media_root))
                    except (OSError, ValueError):
                        continue

            self.reclaim_sqlite_space(200)
            pct = float(usage_fn(self.media_root))

        result = {
            "disk_pct": round(pct, 2),
            "warned": warned,
            "quota_exceeded": quota_exceeded,
            "cleaned_uploads": cleaned_uploads,
            "purged_demo": purged_demo,
            "purged_closed_clips": purged_closed_clips,
            "purged_yellow_clips": purged_yellow_clips,
            "critical": pct >= critical_pct,
            "at": now,
        }
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO settings VALUES('disk_guard',?)", (json.dumps(result),))
        return result

    def count_events(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM events").fetchone()
        return int(row["cnt"]) if row else 0

    def count_events_today(self, level: str | None = None) -> int:
        """Count events recorded since 00:00:00 Vietnam today (used for yellow_daily_cap)."""
        now_dt = datetime.now(VN)
        start_of_day = now_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._lock, closing(self._connect()) as conn:
            if level:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events WHERE level = ? AND created_epoch >= ? AND event_kind NOT IN ('tamper','fall') AND json_extract(payload_json,'$.origin') IS NOT 'manual' AND json_extract(payload_json,'$.is_demo') IS NOT 1",
                    (level, start_of_day),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events WHERE created_epoch >= ?",
                    (start_of_day,),
                ).fetchone()
        return int(row["cnt"]) if row else 0


VN = timezone(timedelta(hours=7))


def epoch(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def is_open(e):
    return e.review.review_state in ("pending", "uncertain") or (
        e.review.review_state == "acknowledged" and e.event_kind != "tamper"
    )


def eligible(db, e):
    return (
        e.privacy.protected_media
        and e.privacy.clip_state == "ready"
        and e.origin == "camera"
        and not e.is_demo
        and e.event_kind != "tamper"
        and bool(e.review.training_label)
        and bool(e.review.reviewed_by)
        and (db.event_media_dir(e.event_id) / "clip.mp4").is_file()
    )


def enqueue(c, eid, task, now, recipient):
    if recipient in ("main", "backup"):
        shift = c.execute("SELECT main,backup FROM duty WHERE starts<=? AND ends>?", (now, now)).fetchone()
        recipient = ("user:" + shift[recipient]) if shift else "desk"
    c.execute(
        "INSERT OR IGNORE INTO outbox(event_id,task,recipient,created,due) VALUES(?,?,?,?,?)",
        (eid, task, recipient, now, now),
    )
