"""Short-lived tracks only. No facial identity or persistent raw video."""

from collections import deque

import cv2
import numpy as np


def fused_probability(logit_a, logit_b, occlusion, cfg):
    w = float(np.clip(cfg.get("beta", 0.55) + cfg.get("occlusion_slope", 0.35) * occlusion, 0.15, 0.90))
    z = ((1 - w) * logit_a + w * logit_b) / max(0.1, cfg.get("temperature", 1.0))
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))


class Evidence:
    """Three seconds on either side of the trigger. Do not pad missing footage."""

    def __init__(self):
        self.ring = deque(maxlen=192)
        self.pending = {}

    def begin(self, eid, now):
        self.pending[eid] = (now, [(t, f) for t, f in self.ring if now - 3 <= t <= now])

    def update(self, now, frame=None):
        if frame is not None:
            self.ring.append((now, frame))
            while self.ring and self.ring[0][0] < now - 3.2:
                self.ring.popleft()
        for eid, (trigger, frames) in list(self.pending.items()):
            if frame is not None and now <= trigger + 3.1:
                frames.append((now, frame))
            if frame is not None and now < trigger + 3:
                continue
            del self.pending[eid]
            if len(frames) < 2:
                yield eid, [], 1, False
                continue
            stamps = np.array([p[0] for p in frames])
            gaps = np.diff(stamps)
            full = trigger - stamps[0] >= 2.75 and stamps[-1] - trigger >= 2.75 and gaps.max() <= 1.15
            duration = 6 if full else min(6, float(np.minimum(gaps, 1.0).sum()))
            yield eid, [p[1] for p in frames], len(frames) / max(duration, 0.01), full


class Observations:
    def __init__(self):
        self.tracks = {}
        self.corners = {}
        self.reference = None
        self.previous = None
        self.shifted = False
        self.freeze_count = 0

    def scene(self, gray):
        thumb = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        self.freeze_count = self.freeze_count + 1 if np.array_equal(thumb, self.previous) else 0
        self.previous = thumb
        centered = thumb.astype(np.float32) - thumb.mean()
        if self.reference is None:
            self.reference = centered
        elif np.std(centered) > 8 and np.std(self.reference) > 8:
            corr = float(np.mean(centered * self.reference) / (centered.std() * self.reference.std()))
            self.shifted = corr < 0.32
        return not self.shifted and self.freeze_count < 3

    def fall(self, persons, now):
        self.tracks = {k: q for k, q in self.tracks.items() if now - q[-1][0] < 1.2}
        onset = None
        for p in persons:
            x, y, x2, y2 = p.bbox
            w, h = max(x2 - x, 1), max(y2 - y, 1)
            q = self.tracks.setdefault(p.track_id, deque(maxlen=64))
            q.append((now, w / h, y, h))
            while q and now - q[0][0] > 2.4:
                q.popleft()
            # Fast head drop out of standing, then horizontal for at least 0.4 s.
            if w / h < 1.45 or len(q) < 4:
                continue
            flat = now
            for t, ratio, _, _ in reversed(q):
                if ratio < 1.35:
                    break
                flat = t
            if now - flat >= 0.4:
                for t, ratio, top, height in q:
                    if 0 < flat - t <= 1.1 and ratio < 0.88 and y - top > 0.42 * height:
                        onset = t
                        break
        return onset

    def corner(self, pair, people, width, height, now):
        self.corners = {k: v for k, v in self.corners.items() if now - v[1] < 1.5}
        edge = False
        for p in people:
            if p.track_id in pair.pair_id:
                a, b, c, d = p.bbox
                edge |= a < width * 0.08 or c > width * 0.92 or b < height * 0.05
        speeds = sorted(float(np.linalg.norm(v)) for v in pair.velocities)
        pid = pair.pair_id
        if not edge or pair.normalized_distance > 1.6:
            self.corners.pop(pid, None)
            return False
        t, _, press = self.corners.get(pid, (now, now, False))
        press |= speeds[1] > max(12.0, speeds[0] * 2.0)
        self.corners[pid] = (t, now, press)
        return press and now - t >= 3
