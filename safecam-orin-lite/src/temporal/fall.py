"""Opt-in single-track geometry. This is a review cue, not a diagnosis."""
from collections import deque
from dataclasses import dataclass,field
import numpy as np
from src.temporal.inference import Observation


@dataclass
class Track:
    upright: deque = field(default_factory=deque)
    since: float | None = None
    last: float = -1
    fired: bool = False
    box: object = None
    solo: bool = False


def overlaps(a,b):
    low = np.maximum(a[:2],b[:2])
    high = np.minimum(a[2:],b[2:])
    area = np.maximum(high-low,0).prod()
    return area >= .4*max(1,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


class Falls:
    def __init__(self):
        self.active = {}

    def step(self,t,people):
        events = []
        self.active = {i:s for i,s in self.active.items() if 0<t-s.last<=.35}
        for p in people:
            j = p.joints
            if (p.track<0 or not np.isfinite(j).all()
                    or min(j[[5,6,11,12],2]) < .25):
                continue
            hip = j[11:13,:2].mean(0)
            shoulder = j[5:7,:2].mean(0)
            dx,dy = hip-shoulder
            h = float(np.hypot(dx,dy))
            x,y,r,b = p.box
            ratio = (r-x)/max(1,b-y)
            is_up = dy>=12 and dy>abs(dx) and ratio<.95
            is_down = ratio>=1.05 and abs(dx)>=abs(dy)*.85
            # Bridge a short ByteTrack reset only after an observed drop.
            if is_down and p.track not in self.active and len(people)==len(self.active)==1:
                previous,old = next(iter(self.active.items()))
                if old.solo and old.since is not None and overlaps(old.box,p.box):
                    self.active[p.track] = self.active.pop(previous)
            s = self.active.setdefault(p.track,Track())
            s.last,s.box,s.solo = t,p.box.copy(),len(people)==1
            while s.upright and t-s.upright[0][0]>.8:
                s.upright.popleft()
            if not is_down:
                s.since = None
            if is_up:
                s.fired = False
                s.upright.append((t,hip[1],shoulder[1],h))
                continue
            if s.fired or not is_down:
                continue
            if s.since is None and len(s.upright)>=3:
                if any(hip[1]-a>=.30*size and shoulder[1]-c>=1.0*size
                       for _,a,c,size in s.upright):
                    s.since = t
            if s.since is not None and t-s.since>=1.5-1e-6:
                events.append(Observation((p.track,),s.since,"F","FALL_REVIEW"))
                s.fired = True
                s.upright.clear()
        return events
