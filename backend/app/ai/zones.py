"""Per-zone occupancy without retaining identities."""
from dataclasses import dataclass

import cv2
import numpy as np

from backend.app.core.models import ZoneVisit


def foot(person):
    ankles = person.keypoints[15:17]
    if len(ankles) == 2 and np.all(ankles[:, 2] >= 0.4):
        return tuple(map(float, ankles[:, :2].mean(axis=0)))
    left, _, right, bottom = person.bbox
    return float((left + right) / 2), float(bottom)


@dataclass
class Occupancy:
    contour: np.ndarray
    name: str
    known: bool = False
    event_id: str | None = None
    count: int = 0
    empty_since: float | None = None


class ZoneMonitor:
    def __init__(self, zones=(), size=(672, 384)):
        self.zones = {
            z.id: Occupancy(np.float32(np.array(z.points) * size), z.name)
            for z in zones if z.enabled
        }

    def interrupt(self):
        for z in self.zones.values():
            z.empty_since = None
            z.known = False

    def update(self, people, now, stamp, emit, change):
        feet = [foot(p) for p in people]
        for key, z in self.zones.items():
            count = sum(cv2.pointPolygonTest(z.contour, pt, False) >= 0 for pt in feet)
            if count:
                z.empty_since = None
                if not z.event_id:
                    visit = ZoneVisit(id=key, name=z.name, count=count, unknown_entry=not z.known)
                    z.event_id = emit(visit)
                elif count != z.count:
                    change(z.event_id, count, stamp)
                z.count = count
            elif z.event_id:
                if z.empty_since is None:
                    z.empty_since = now
                if now - z.empty_since >= 2:
                    change(z.event_id, 0, stamp)
                    z.event_id, z.count = None, 0
            z.known = True

    def occupied(self):
        return [z.event_id for z in self.zones.values() if z.event_id]
