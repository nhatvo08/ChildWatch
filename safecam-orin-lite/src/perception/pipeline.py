"""Single-stream tracking and inference shared by desktop and headless clients."""
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs
from src.temporal.inference import Monitor,score


class Pipeline:
    def __init__(self,fps,predict=score):
        self.tracker = Tracker(fps)
        self.pairs = Pairs()
        self.monitor = Monitor(predict)

    def step(self,t,boxes,masks=()):
        people = self.tracker.update(t,boxes)
        ranked = self.pairs.step(t,people,masks)
        return people,ranked,self.monitor.tick(t,ranked)
