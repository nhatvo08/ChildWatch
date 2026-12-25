"""Single-stream tracking and inference shared by desktop and headless clients."""
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs
from src.temporal.inference import Monitor,score
from src.temporal.fall import Falls


class Pipeline:
    def __init__(self,fps,predict=score,fall_enabled=False):
        self.falls = Falls() if fall_enabled else None
        self.tracker = Tracker(fps)
        self.pairs = Pairs()
        self.monitor = Monitor(predict)

    def step(self,t,boxes,masks=()):
        people = self.tracker.update(t,boxes)
        ranked = self.pairs.step(t,people,masks)
        events = self.monitor.tick(t,ranked)
        if self.falls is not None:
            events.extend(self.falls.step(t,people))
        return people,ranked,events
