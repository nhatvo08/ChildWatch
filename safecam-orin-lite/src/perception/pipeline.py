"""Single-stream tracking and inference shared by desktop and headless clients."""
import numpy as np
from src.ingest.roi import PairROIBuffer
from src.perception.detail import detect_frame
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs
from src.temporal.inference import Monitor,score
from src.temporal.fall import Falls


class Pipeline:
    def __init__(self,fps,predict=score,fall_enabled=False,*,tier2b=None,alpha=.5):
        self.falls = Falls() if fall_enabled else None
        self.tracker = Tracker(fps)
        self.pairs = Pairs()
        self.monitor = Monitor(predict,tier2b=tier2b,alpha=alpha)
        self.roi_buffer = PairROIBuffer() if tier2b is not None else None
        self.activity = np.zeros((2,2))
        self.zoom_state = {}

    def detect(self,pose,image):
        return detect_frame(pose,image,self.activity,self.zoom_state)

    def step(self,t,boxes,masks=(),*,frame=None):
        people = self.tracker.update(t,boxes)
        ranked = self.pairs.step(t,people,masks,watching=self.monitor.states)
        if self.roi_buffer is not None and frame is not None:
            self.roi_buffer.update(t,frame,people,ranked)
        events = self.monitor.tick(t,ranked,roi_buffer=self.roi_buffer)
        if self.falls is not None:
            events.extend(self.falls.step(t,people))
        return people,ranked,events
