"""Short-lived tracks only. No facial identity or persistent raw video."""

from collections import deque

import cv2
import numpy as np


def fused_probability(logit_a, logit_b, occlusion, cfg):
    w = float(np.clip(cfg.get("beta", 0.55) + cfg.get("occlusion_slope", 0.35) * occlusion, 0.15, 0.90))
    z = ((1 - w) * logit_a + w * logit_b) / max(0.1, cfg.get("temperature", 1.0))
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))


class Evidence:
    """Share protected frames across overlapping windows. Time is in source seconds."""

    def __init__(self):
        self.ring = deque(maxlen=210)
        self.pending = {}
        self.timing = {}

    def begin(self, eid, onset, violence=False):
        start, end = (onset - 8, onset + 7) if violence else (onset - 3, onset + 3)
        frames = [(t, f) for t, f in self.ring if start - 1e-6 <= t < end - 1e-6]
        self.pending[eid] = (onset, start, end, violence, frames)

    def sample_keyframes(self, onset=None, count=3, window_sec=3.0):
        """Return up to `count` blurred frames sampled around `onset` from `self.ring`."""
        if not self.ring or count <= 0:
            return []
        if onset is not None:
            nearby = [f for t, f in self.ring if abs(t - onset) <= window_sec]
            pool = nearby if nearby else [f for _, f in self.ring]
        else:
            pool = [f for _, f in self.ring]
        if not pool:
            return []
        idxs = np.linspace(0, len(pool) - 1, num=count, dtype=int)
        return [pool[int(i)] for i in idxs]

    def update(self, now, frame=None):
        if frame is not None:
            self.ring.append((now, frame))
            while self.ring and self.ring[0][0] < now - 17:
                self.ring.popleft()
        for eid, (onset, start, end, violence, frames) in list(self.pending.items()):
            if frame is not None:
                if now < end - 1e-6 or (not violence and now <= end):
                    frames.append((now, frame))
                if now < end - 1e-6:
                    continue
            del self.pending[eid]
            if len(frames) < 2:
                yield eid, [], 1, False
                continue
            stamps = [t for t, _ in frames]
            intervals = np.diff(stamps)
            step = min(1., float(np.median(intervals[-12:])))
            if not violence:
                full = onset - stamps[0] >= 2.75 and stamps[-1] - onset >= 2.75 and intervals.max() <= 1.15
                duration = 6 if full else min(6, float(np.minimum(intervals, 1.).sum()))
            else:
                # One second is the longest normal interval during camera hibernation.
                gaps, pts = [], [0]
                elapsed = 0.
                for t, delta in zip(stamps, intervals):
                    if delta > 1.15:
                        gaps.append((round(t + step - onset, 3), round(t + delta - onset, 3)))
                        delta = step
                    elapsed += delta
                    pts.append(round(elapsed * 1000))
                stop = min(end, stamps[-1] + step)
                if end - stamps[-1] <= step * 1.35:
                    stop = end
                duration = round(elapsed + stop - stamps[-1], 3)
                before = max(0., min(duration, onset - stamps[0] - sum(
                    max(0., min(0., b) - a) for a, b in gaps)))
                full = not gaps and stamps[0] - start <= 0.09 and end - stop < 0.001
                self.timing[eid] = dict(
                    pts=pts, start=stamps[0] - onset, end=stop - onset,
                    clip_before_sec=round(before, 3), clip_after_sec=round(duration - before, 3),
                    clip_gaps_sec=gaps,
                )
            yield eid, [f for _, f in frames], len(frames) / max(duration, 0.01), full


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
