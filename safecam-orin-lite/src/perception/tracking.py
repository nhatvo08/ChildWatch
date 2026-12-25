from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from src.perception.pose import Person


class Tracker:
    """One tracker per video. Never reuse trails across seeks or long interruptions."""

    def __init__(self, fps=12):
        self.backend = BYTETracker(SimpleNamespace(
            track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
            track_buffer=max(fps, int(round(fps * 1.5))), match_thresh=.8, fuse_score=False))
        self.last = None
        self.trails = {}

    def update(self, t: float, people: list[Person]) -> list[Person]:
        if self.last is not None and (t <= self.last or t - self.last > 1):
            self.backend.reset()
            self.trails.clear()
        self.last = t
        boxes = np.array([[*p.box, p.confidence, 0] for p in people],
                         dtype=np.float32).reshape(-1, 6)
        tracks = self.backend.update(Boxes(boxes, (384, 672)))
        out = []
        for row in tracks:
            pid, idx = int(row[4]), int(row[-1])
            p = replace(people[idx], track=pid)
            out.append(p)
            x, y = (p.box[:2] + p.box[2:]) / 2
            self.trails.setdefault(pid, deque(maxlen=40)).append((t, int(x), int(y)))
        self.trails = {k: v for k, v in self.trails.items() if t - v[-1][0] <= 1}
        return out
