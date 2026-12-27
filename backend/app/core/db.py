"""Offline SQLite event queue (runtime/events_queue.db) with 30-day auto-purge.

Uses 100% parameterized SQLite queries, WAL journaling, and strict event_id
allowlist validation to prevent SQL injection and path traversal.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from backend.app.core.models import ClipState, EventRecord

EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

REVIEW_TO_TRAINING_LABEL: dict[str, str | None] = {
    "confirmed_violence": "fight",
    "playful": "non_fight_playful",
    "false_positive": "false_positive",
    "acknowledged": None,
}


def resolve_training_label(review_state: str, event_kind: str) -> str | None:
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
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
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
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_created_epoch ON events (created_epoch DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_level ON events (level)"
            )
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
                INSERT OR REPLACE INTO events (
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

    def update_review(
        self,
        event_id: str,
        review_state: Literal["confirmed_violence", "playful", "false_positive", "acknowledged"],
        note: str = "",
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
            training_label = resolve_training_label(review_state, record.event_kind)
            record.review.review_state = review_state
            record.review.training_label = training_label
            record.review.note = note.strip()

            conn.execute(
                """
                UPDATE events
                SET review_state = ?, training_label = ?, review_note = ?, payload_json = ?
                WHERE event_id = ?
                """,
                (
                    review_state,
                    training_label,
                    record.review.note,
                    record.model_dump_json(),
                    event_id,
                ),
            )
            conn.commit()
        self._sync_feedback_jsonl()
        return record

    def _sync_feedback_jsonl(self) -> None:
        """Persist reviewed events to runtime/feedback_labels.jsonl for active learning & audit."""
        feedback_path = self.db_path.parent / "feedback_labels.jsonl"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT event_id, event_kind, review_state, training_label, review_note, clip_state, onset_utc
                FROM events
                WHERE review_state != 'pending'
                ORDER BY created_epoch DESC
                """
            ).fetchall()
        lines: list[str] = []
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for r in rows:
            clip_file = self.media_root / str(r["event_id"]) / "clip.mp4"
            item = {
                "event_id": str(r["event_id"]),
                "event_kind": str(r["event_kind"]),
                "review_state": str(r["review_state"]),
                "training_label": r["training_label"],
                "note": str(r["review_note"] or ""),
                "onset_utc": str(r["onset_utc"]),
                "clip_ready": bool(r["clip_state"] == "ready" and clip_file.is_file()),
                "clip_path": str(clip_file) if clip_file.is_file() else None,
                "synced_utc": now_utc,
            }
            lines.append(json.dumps(item, ensure_ascii=False))
        feedback_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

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
            "playful": 0,
            "false_positive": 0,
            "acknowledged": 0,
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
            return record

    def purge_expired(self, days: int = 30, now_epoch: float | None = None) -> int:
        """Delete events older than `days` along with their keyframes and MP4 clips."""
        now_ts = time.time() if now_epoch is None else float(now_epoch)
        cutoff = now_ts - max(1, int(days)) * 86400.0
        with self._lock, closing(self._connect()) as conn:
            expired_rows = conn.execute(
                "SELECT event_id FROM events WHERE created_epoch < ?",
                (cutoff,),
            ).fetchall()
            expired_ids = [str(r["event_id"]) for r in expired_rows]
            if not expired_ids:
                return 0
            conn.execute("DELETE FROM events WHERE created_epoch < ?", (cutoff,))
            conn.commit()

        for eid in expired_ids:
            try:
                mdir = self.event_media_dir(eid)
                if mdir.is_dir():
                    shutil.rmtree(mdir, ignore_errors=True)
            except ValueError:
                continue
        return len(expired_ids)

    def count_events(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM events").fetchone()
        return int(row["cnt"]) if row else 0

    def count_events_today(self, level: str | None = None) -> int:
        """Count events recorded since 00:00:00 UTC today (used for yellow_daily_cap)."""
        now_dt = datetime.now(timezone.utc)
        start_of_day = now_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._lock, closing(self._connect()) as conn:
            if level:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events WHERE level = ? AND created_epoch >= ?",
                    (level, start_of_day),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events WHERE created_epoch >= ?",
                    (start_of_day,),
                ).fetchone()
        return int(row["cnt"]) if row else 0
