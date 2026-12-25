"""Pair selection and identical causal feature construction for training and playback."""
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np


def body(j):
    hips = j[..., 11:13, :2].mean(-2)
    length = np.linalg.norm(j[..., 5:7, :2].mean(-2) - hips, axis=-1)
    return hips, np.maximum(length, 5.)


def tensor(history):
    """Return C,T,V,M. Missing prefix is masked, never borrowed from future frames."""
    times = np.array([t for t, _ in history])
    points = np.stack([v for _, v in history])  # T,M,V,3
    target = np.linspace(times[-1] - 3.2, times[-1], 48)
    right = np.searchsorted(times, target).clip(0, len(times)-1)
    left = (right-1).clip(0)
    mix = ((target-times[left]) / np.maximum(times[right]-times[left], 1e-6)).clip(0, 1)
    pts = points[left] + (points[right]-points[left]) * mix[:, None, None, None]
    hips, h = body(pts)
    xy = (pts[..., :2] - hips[:, :, None]) / h[:, :, None, None]
    gap = (hips[:, ::-1] - hips) / h.mean(1)[:, None, None]
    conf = pts[..., 2:3]
    valid = (conf >= .25) & (target[:, None, None, None] >= times[0]-1e-6)
    valid &= ((times[right] - times[left]) <= .35)[:, None, None, None]
    speed = np.diff(pts[..., :2], axis=0, prepend=pts[:1, ..., :2]) / (3.2/47)
    speed /= h[:, :, None, None]
    speed[1:] *= valid[:-1]
    arr = np.concatenate((xy, conf, speed, np.broadcast_to(gap[:, :, None], xy.shape)), -1)
    arr = np.where(valid, arr.clip(-20, 20), 0)
    return arr.transpose(3, 0, 2, 1).astype(np.float32)


@dataclass
class Dyad:
    key: tuple[int, int]
    history: deque = field(default_factory=lambda: deque(maxlen=42))
    trigger: str = ""
    distance: float = 0
    impulse: float = 0
    duration: float = 0
    surrounded: bool = False
    priority: float = 0
    crowded: bool = False


def reach(j,other,velocity,axis,radius):
    targets = other[[0,5,6,11,12]]
    delta = j[7:11,None,:2]-targets[None,:,:2]
    near = ((delta*delta).sum(2)<radius**2) & (targets[:,2]>=.25)
    return max(np.where(near.any(1),velocity @ axis,0))


def encircled(origin, neighbors):
    if len(neighbors) < 3:
        return False
    vectors = np.stack(neighbors) - origin
    angles = np.sort(np.arctan2(vectors[:, 1], vectors[:, 0]))
    return np.diff(np.r_[angles, angles[0] + 2*np.pi]).max() <= np.pi + 1e-6


class Pairs:
    def __init__(self):
        self.last = None
        self.active = {}
        self.previous = {}
        self.since = {}
        self.rings = {}

    def step(self, t, people, masks=(), watching=()):
        dt = 0 if self.last is None else t - self.last
        if not 0 < dt <= .35:
            self.__init__()
        self.last = t
        data = {}
        for p in people:
            j = p.joints
            if np.min(j[[5,6,11,12], 2]) < .25:
                continue
            center, h = body(j)
            if any(cv2.pointPolygonTest(np.asarray(m, np.float32), tuple(map(float, center)), False)
                   >= 0 for m in masks):
                self.rings.pop(p.track,None)
                continue
            old = self.previous.get(p.track)
            velocity = np.zeros((4, 2))
            if old is not None:
                ok = (j[7:11,2] >= .4) & (old[7:11,2] >= .4)
                # Subtract translation of the person to reject ordinary walking.
                velocity = (j[7:11,:2]-old[7:11,:2] - (center-body(old)[0])) / (dt*h)
                velocity[~ok] = 0
            data[p.track] = (j, center, h, velocity)
        # Keep observed joints once per ID. Only materialize the top eight pairs.
        self.rings = {k:v for k,v in self.rings.items() if t-v[-1][0]<=.35}
        for k,(j,*_) in data.items():
            ring = self.rings.setdefault(k,deque(maxlen=42))
            ring.append((t,j.copy()))
            while t-ring[0][0]>3.2+1e-6:
                ring.popleft()
        self.previous = {k:v[0] for k,v in data.items()}
        group = {k:encircled(a, [b for i, (_, b, _, _) in data.items()
                                if i != k and np.linalg.norm(b-a) < 2.5*h])
                 for k, (_, a, h, _) in data.items()}
        timers, ranked = {}, []
        for a,b in combinations(sorted(data), 2):
            ja, ca, ha, va = data[a]
            jb, cb, hb, vb = data[b]
            key = a,b
            norm = np.linalg.norm(cb-ca)
            dist = float(2*norm / (ha+hb))
            around = (group[a] or group[b]) and dist <= 2.5
            if dist > 4 and key not in self.active:
                continue
            direction = (cb-ca) / max(norm, 1)
            if len(data)>=7:
                # A wrist flick in the same direction as a distant child is
                # insufficient. Require a nearby opposing torso or head.
                radius = .95*(ha+hb)/2
                impulse = float(max(0,reach(ja,jb,va,direction,radius),
                                      reach(jb,ja,vb,-direction,radius)))
            else:
                impulse = float(max(0, max(va @ direction), max(vb @ -direction)))
            duration = 0.
            for condition, kind in [(dist < .45, "close"), (around, "group")]:
                if condition:
                    timers[key,kind] = self.since.get((key,kind), t)
                    duration = max(duration, t-timers[key,kind])
            trigger = "B" if duration >= 3 else ("K" if dist < 3 and impulse >= 2 else "")
            score = 20*bool(trigger) + min(impulse, 8) + 3*min(duration, 3) + 1/(.3+dist)
            score += 12*(key in watching) + 1.5*(key in self.active)
            if dist <= 4:
                ranked.append((score, key, trigger, dist, duration, impulse, around))
        self.since = timers
        selected = {}
        for score, key, trigger, dist, duration, impulse, around in sorted(ranked, reverse=True)[:8]:
            dyad = self.active.get(key, Dyad(key))
            dyad.priority, dyad.impulse, dyad.distance = score, impulse, dist
            dyad.duration, dyad.trigger, dyad.surrounded = duration, trigger, around
            dyad.crowded = len(data)>=7
            a,b = key
            if key not in self.active:
                other = dict(self.rings[b])
                for at,j in self.rings[a]:
                    if at in other:
                        dyad.history.append((at,np.stack((j,other[at]))))
            else:
                dyad.history.append((t,np.stack((data[a][0],data[b][0]))))
            while t-dyad.history[0][0] > 3.2+1e-6:
                dyad.history.popleft()
            selected[key] = dyad
        self.active = selected
        return list(selected.values())
