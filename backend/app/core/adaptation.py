"""Local companion classifier. Core weights, thresholds and alert channels stay independent."""

import hashlib
import json
import time
from datetime import datetime
from uuid import uuid4

import cv2
import numpy as np

from backend.app.core.db import VN, eligible
from backend.app.core.models import EventRecord


def get(c, key, default=None):
    row = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(c, key, value):
    c.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, json.dumps(value, allow_nan=False)))


def context(gray, people, motion):
    h, w = gray.shape
    cells = [0] * 6
    for p in people:
        x, _, right, bottom = p.bbox
        cells[min(1, max(0, int(bottom / h * 2))) * 3 + min(2, max(0, int((x + right) / 2 / w * 3)))] += 1
    return [round(float(gray.mean() / 255), 3), round(float(np.clip(motion, 0, 1)), 3), *cells]


def features(e, scene):
    return [
        e.scores.dyad_gcn,
        e.scores.videomae_small,
        e.scores.fusion_score,
        int(e.event_kind == "bullying_corner"),
        *scene[:2],
        min(1, sum(scene[2:]) / 10),
    ]


def probability(model, x):
    return float(1 / (1 + np.exp(-np.clip(np.dot([1, *x], model["weights"]), -30, 30))))


def measure(model, rows):
    labels = np.array([r["y"] for r in rows], bool)
    if not labels.any() or labels.all():
        return None
    pred = np.array([probability(model, r["x"]) >= 0.5 for r in rows]) if model else np.ones(len(rows), bool)
    return dict(
        positive=int(sum(labels)),
        negative=int(sum(~labels)),
        recall=float(pred[labels].mean()),
        fpr=float(pred[~labels].mean()),
        missed=int(sum(~pred & labels)),
        correct=int(sum(pred & labels)),
        false_positive=int(sum(pred & ~labels)),
    )


def improves(new, old):
    return bool(
        new
        and old
        and new["recall"] >= old["recall"] - 0.01
        and new["missed"] <= old["missed"]
        and new["fpr"] <= old["fpr"]
        and (new["recall"] > old["recall"] or new["fpr"] < old["fpr"])
    )


def readiness(rows, minimum):
    days = sorted({r["day"] for r in rows})
    hold = set(days[-max(1, len(days) // 3):])
    def counts(test):
        part = [r["y"] for r in rows if (r["day"] in hold) == test]
        return dict(positive=part.count(1), negative=part.count(0))
    train, test = counts(False), counts(True)
    return dict(days=len(days), train=train, holdout=test,
                ready=len(days) >= 3 and minimum > 0 and
                min(*train.values(), *test.values()) >= minimum)


def fit(rows, minimum, active, environment):
    """Group by local date, keep newest dates separate. Fixed .5 decision threshold."""
    days = sorted({r["day"] for r in rows})
    if not minimum or len(days) < 3:
        raise ValueError("Cần cấu hình số mẫu tối thiểu và thu mẫu trong ít nhất 3 ngày.")
    hold = set(days[-max(1, len(days) // 3) :])
    train = [r for r in rows if r["day"] not in hold]
    test = [r for r in rows if r["day"] in hold]
    if any(sum(r["y"] == label for r in part) < minimum for part in (train, test) for label in (0, 1)):
        raise ValueError(f"Cần ít nhất {minimum} ca thật và {minimum} ca âm trong mỗi nhóm học và đối chiếu.")
    x = np.array([[1, *r["x"]] for r in train])
    y = np.array([r["y"] for r in train])
    weights = np.zeros(x.shape[1])
    for _ in range(500):
        pred = 1 / (1 + np.exp(-np.clip(x @ weights, -30, 30)))
        weights -= 0.4 * (x.T @ (pred - y) / len(x) + 0.002 * weights)
    model = dict(
        id=uuid4().hex[:12],
        environment=environment,
        created=time.time(),
        weights=weights.tolist(),
        train=len(train),
        holdout=len(test),
        sources={r["id"]: r["version"] for r in rows},
    )
    model.update(baseline=measure(active, test), candidate=measure(model, test))
    model["improved"] = improves(model["candidate"], model["baseline"])
    return model


def usable_clip(path, privacy=None):
    target = 6
    if privacy and privacy.clip_policy == "violence_8_7":
        if (privacy.clip_gaps_sec or abs((privacy.clip_before_sec or 0) - 8) > .09
                or abs((privacy.clip_after_sec or 0) - 7) > .09):
            return None
        target = 15
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        n = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or n < 12 or abs(n / fps - target) > .2:
            return None
        digest = hashlib.sha256()
        for index in (0, int(n / 2), int(n - 1)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                return None
            digest.update(cv2.resize(frame, (16, 9)).tobytes())
        return digest.hexdigest()
    finally:
        capture.release()


MAX_PENDING_SAMPLES = 200


class Companion:
    def __init__(self, db, max_pending_samples: int = MAX_PENDING_SAMPLES):
        self.db = db
        self.max_pending_samples = max(1, int(max_pending_samples))
        self.last = 0.0
        self.scene = None
        self.profile = {}
        with db.tx() as c:
            self.policy = get(
                c, "policy", dict(environment="default", consent=False, reference="", minimum=0)
            )
            self.active = get(c, "active")
            self.trial = get(c, "trial")
            c.execute("""CREATE TABLE IF NOT EXISTS observations(
              day TEXT,environment TEXT,version TEXT,seconds INTEGER DEFAULT 0,PRIMARY KEY(day,environment,version))""")
            self.invalidate(c)
            self.refresh(c)

    def refresh(self, c):
        groups = {}
        for r in c.execute(
            "SELECT features,at FROM samples WHERE environment=? AND label='normal'",
            (self.policy["environment"],),
        ):
            hour = datetime.fromtimestamp(r[1], VN).hour
            groups.setdefault(hour, []).append(json.loads(r[0]))
        self.profile = {h: np.round(np.mean(items, axis=0), 3).tolist() for h, items in groups.items()}

    def observe(self, gray, people, motion, normal, protected=None):
        if not self.policy["consent"]:
            return
        self.scene = context(gray, people, motion)
        now = time.time()
        if not normal or now - self.last < 300:
            return
        self.last = now
        with self.db.tx() as c:
            if self.policy["consent"]:
                sample = "OBS-" + uuid4().hex
                if protected is not None:
                    preview = cv2.resize(protected, (336, 192), interpolation=cv2.INTER_AREA)
                    ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        c.execute("INSERT INTO sample_images VALUES(?,?)", (sample, encoded.tobytes()))
                c.execute(
                    "INSERT INTO samples VALUES(?,?,?,?,?,?)",
                    (
                        sample,
                        self.policy["environment"],
                        now,
                        json.dumps(self.scene),
                        "pending",
                        None,
                    ),
                )
                c.execute(
                    """DELETE FROM samples WHERE id IN (
                        SELECT id FROM samples WHERE environment=? AND label='pending'
                        ORDER BY at DESC, rowid DESC LIMIT -1 OFFSET ?
                    )""",
                    (self.policy["environment"], self.max_pending_samples),
                )

    def annotate(self, e):
        e.environment = self.policy["environment"]
        if not self.policy["consent"] or not self.scene or e.is_demo or e.event_kind in ("tamper", "restricted_entry"):
            return
        now = time.time()
        with self.db.tx() as c:
            if not self.policy["consent"] or not self.scene or self.policy["environment"] != e.environment:
                return
            x = features(e, self.scene)
            c.execute(
                "INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?,?)",
                (e.event_id, e.environment, now, json.dumps(x), "event", None),
            )
        active = self.active
        if active and e.level == "YELLOW_REVIEW" and e.event_kind != "fall":
            score = probability(active, x)
            e.learning_hint = (
                "Ưu tiên kiểm tra" if score >= 0.5 else "Có nét giống các ca báo nhầm"
            ) + f" · {active['id']}"
        elif self.profile:
            avg = self.profile.get(datetime.now(VN).hour)
            if avg and sum(self.scene[2:]) > sum(avg[2:]) + 2:
                e.learning_hint = "Đông người hơn thường lệ trong khung giờ này"

    def rows(self):
        with self.db.tx() as c:
            records = c.execute(
                """SELECT payload_json,features,at FROM samples JOIN events ON samples.id=events.event_id
                WHERE samples.environment=? AND label='event' ORDER BY at""",
                (self.policy["environment"],),
            ).fetchall()
        rows, excluded, seen = [], {}, set()
        for payload, values, ts in records:
            e = EventRecord.model_validate_json(payload)
            if (
                e.level != "YELLOW_REVIEW"
                or not eligible(self.db, e)
                or e.event_kind == "fall"
                or e.review.verified_kind == "fall"
            ):
                excluded[e.event_id] = "Chưa có kết luận, clip chưa đủ hoặc thuộc kênh té ngã riêng"
                continue
            digest = usable_clip(self.db.event_media_dir(e.event_id) / "clip.mp4", e.privacy)
            if not digest or digest in seen:
                excluded[e.event_id] = "Clip lỗi hoặc trùng"
                continue
            seen.add(digest)
            rows.append(
                dict(
                    id=e.event_id,
                    at=ts,
                    day=str(datetime.fromtimestamp(ts, VN).date()),
                    x=json.loads(values),
                    y=int(e.review.review_state == "confirmed_violence"),
                    version=e.review.reviewed_at_utc,
                    label=e.review.training_label,
                )
            )
        return rows, excluded

    def invalidate(self, c):
        # Updating or revoking a label invalidates every dependent version, including rollback.
        versions = {
            r[0]: r[1]
            for r in c.execute(
                """SELECT id,json_extract(payload_json,'$.review.reviewed_at_utc')
            FROM samples JOIN events ON events.event_id=samples.id WHERE samples.environment=?""",
                (self.policy["environment"],),
            )
        }

        def valid(m):
            return m is None or (
                self.policy["consent"]
                and m["environment"] == self.policy["environment"]
                and all(versions.get(k) == v for k, v in m["sources"].items())
            )

        for attr in ("active", "trial"):
            model = getattr(self, attr)
            if not valid(model):
                put(c, "withdrawn", {"id": model["id"], "at": time.time()})
                setattr(self, attr, None)
                put(c, attr, None)
        put(c, "previous", [m for m in get(c, "previous", []) if valid(m)])

    def compare(self, c, rows):
        if not self.trial:
            return {}
        m = self.trial
        recent = [r for r in rows if r["at"] > m["created"] and r["id"] not in m["sources"]]
        shadow = measure(m, recent)
        old = measure(self.active, recent)
        days = c.execute(
            "SELECT COUNT(*) FROM observations WHERE version=? AND seconds>=3600", (m["id"],)
        ).fetchone()[0]
        return dict(
            days=days,
            shadow=shadow,
            old=old,
            can_publish=bool(days >= 7 and m["improved"] and improves(shadow, old)),
        )
