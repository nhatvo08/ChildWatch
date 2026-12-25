"""Append-only, hash-chained local audit log. Never records raw media or notes."""
import hashlib
import json
from pathlib import Path
from threading import Lock
import time

GENESIS = "0" * 64


def _canonical(entry):
    return json.dumps(entry, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _sanitize_detail(detail):
    if not detail:
        return {}
    clean = {}
    for k, v in detail.items():
        key = str(k)[:48]
        if v is None or isinstance(v, (bool, int, float)):
            clean[key] = v
        elif isinstance(v, str):
            clean[key] = v[:80]
        elif isinstance(v, (list, tuple)) and len(v) <= 8:
            clean[key] = [x for x in v if isinstance(x, (bool, int, float, str))][:8]
    return clean


class AuditLog:
    """Tamper-evident JSONL hash chain stored alongside the local vault."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root / "audit.jsonl"
        self._lock = Lock()

    def _tail(self):
        if not self.file.is_file():
            return 0, GENESIS
        last = ""
        with self.file.open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    last = stripped
        if not last:
            return 0, GENESIS
        row = json.loads(last)
        return int(row["seq"]), str(row["hash"])

    def record(self, action: str, case_id: str = "", detail=None):
        if not action or not isinstance(action, str):
            raise ValueError("Hành động audit không hợp lệ")
        with self._lock:
            seq, prev = self._tail()
            entry = {
                "seq": seq + 1,
                "ts": round(time.time(), 3),
                "action": action[:64],
                "case_id": str(case_id or "")[:64],
                "detail": _sanitize_detail(detail),
                "prev": prev,
            }
            entry["hash"] = _digest(entry)
            with self.file.open("a", encoding="utf-8") as stream:
                stream.write(_canonical(entry) + "\n")
            return entry

    def entries(self, limit=None):
        with self._lock:
            if not self.file.is_file():
                return []
            with self.file.open("r", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        return rows if limit is None else rows[-limit:]

    def verify(self):
        with self._lock:
            if not self.file.is_file():
                return True, 0, ""
            expected_seq = 1
            expected_prev = GENESIS
            count = 0
            try:
                with self.file.open("r", encoding="utf-8") as stream:
                    for line in stream:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        row = json.loads(stripped)
                        if row.get("seq") != expected_seq:
                            return False, count, f"Sai thứ tự bản ghi tại dòng {expected_seq}"
                        if row.get("prev") != expected_prev:
                            return False, count, f"Đứt chuỗi băm tại dòng {expected_seq}"
                        if row.get("hash") != _digest(row):
                            return False, count, f"Sai chữ ký băm tại dòng {expected_seq}"
                        expected_prev = row["hash"]
                        expected_seq += 1
                        count += 1
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return False, count, f"Lỗi đọc nhật ký kiểm toán: {exc}"
            return True, count, ""
