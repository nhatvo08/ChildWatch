"""Only reduced-detail, masked BGR frames may enter the review buffer."""
from collections import deque
import cv2
import numpy as np
from .assets import PRETRAINED,validate


class Privacy:
    def __init__(self):
        path = validate(PRETRAINED / "yunet_mit.onnx")
        self.detector = cv2.FaceDetectorYN.create(str(path),"",(672,384),.15)
        self.recent = deque(maxlen=9)
        self.failed = False

    def faces(self,frame):
        _,found = self.detector.detect(frame)
        return [] if found is None else found[:,:4]

    def apply(self,frame,people):
        try:
            mask = np.zeros(frame.shape[:2],np.uint8)
            for x,y,w,h in self.faces(frame):
                a,b = int(x-.35*w),int(y-.35*h)
                cv2.rectangle(mask,(a,b),(int(x+1.35*w),int(y+1.35*h)),255,-1)
            for p in people:
                x,y,r,b = p.box
                w,h = r-x,b-y
                points = p.joints[:7]
                visible = points[points[:,2]>.25,:2]
                if not len(visible):
                    cv2.rectangle(mask,(int(x),int(y)),(int(r),int(b)),255,-1)
                    continue
                low = np.minimum(visible.min(0),[x+.15*w,y])
                high = np.maximum(visible.max(0),[r-.15*w,y+.35*h])
                center = tuple(np.int32((low+high)/2))
                axes = tuple(np.int32(np.maximum((high-low)*.5*1.35,15)))
                cv2.ellipse(mask,center,axes,0,0,360,255,-1)
            self.recent.append(mask)
            self.failed = False
            if not np.any(mask):
                return np.zeros_like(frame)
            # Reduce background detail even outside the detection union.
            small = cv2.resize(frame,(84,48),interpolation=cv2.INTER_AREA)
            safe = cv2.resize(small,(672,384),interpolation=cv2.INTER_NEAREST)
            safe[np.maximum.reduce(self.recent)>0] = 32
            return safe
        except Exception:
            self.failed = True
            return np.zeros_like(frame)


class Buffer:
    def __init__(self):
        self.items = deque(maxlen=13)
        self.due = 0

    def add(self,t,safe):
        if t+1e-6<self.due:
            return
        self.due = (int(t*2+1e-6)+1)/2
        while self.items and t-self.items[0][0]>6:
            self.items.popleft()
        for quality in (80,55,30,10):
            ok,jpeg = cv2.imencode(".jpg",safe,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if ok and jpeg.size<35000:
                self.items.append((t,jpeg.tobytes()))
                return
        raise ValueError("Không tạo được ảnh an toàn")

    def three(self,start):
        if not self.items:
            return []
        return [min(self.items,key=lambda r:abs(r[0]-target))[1]
                for target in (start-.5,start+1,start+2.5)]
