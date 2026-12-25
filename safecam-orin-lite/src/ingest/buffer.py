from collections import deque
import cv2


class Buffer:
    def __init__(self):
        self.items = deque(maxlen=13)
        self.due = 0
        self.local = {}

    def add(self,t,safe,people=(),*,preview=None):
        if t+1e-6<self.due:
            return
        self.due = (int(t*2+1e-6)+1)/2
        while self.items and t-self.items[0][0]>6:
            self.items.popleft()
        # Keep temporary track geometry only in the six-second memory buffer.
        tracks = {p.track:tuple(map(int,p.box)) for p in people} if safe.any() else {}
        self.items.append((t,safe.copy(),tracks))
        if preview is not None:
            self.local[t] = preview.copy()
        self.local = {s:self.local[s] for s,_,_ in self.items if s in self.local}

    @staticmethod
    def overlay(item,key):
        _,safe,tracks = item
        safe = safe.copy()
        for pid,color in zip(key,((160,235,55),(80,196,255))):
            if pid not in tracks:
                continue
            x,y,r,b = tracks[pid]
            cv2.rectangle(safe,(x,y),(r,b),color,3,cv2.LINE_AA)
            label = f"#{pid}"
            origin = (x,max(24,y-5))
            cv2.putText(safe,label,origin,0,.8,(15,30,30),5,cv2.LINE_AA)
            cv2.putText(safe,label,origin,0,.8,color,2,cv2.LINE_AA)
        return safe

    def preview(self,event,start):
        items = self.nearest(start)
        if len(items)!=3 or any(t not in self.local for t,_,_ in items):
            return []
        return [cv2.resize(self.overlay((t,self.local[t],tracks),event.key),(336,192),
                           interpolation=cv2.INTER_AREA) for t,_,tracks in items]

    @classmethod
    def encode(cls,item,key):
        safe = cls.overlay(item,key)
        for quality in (80,55,30,10):
            ok,jpeg = cv2.imencode(".jpg",safe,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if ok and jpeg.size<35000:
                return jpeg.tobytes()
        raise ValueError("Không tạo được ảnh an toàn")

    def nearest(self,start):
        if not self.items:
            return []
        return [min(self.items,key=lambda r:abs(r[0]-target))
                for target in (start-.5,start+1,start+2.5)]

    def three(self,start,key=()):
        return [self.encode(item,key) for item in self.nearest(start)]

    def evidence(self,event,start):
        items = self.nearest(start)
        size = 1 if event.channel=="F" else 2
        visible = [len(event.key)==size and all(k in tracks for k in event.key)
                   for _,_,tracks in items]
        event.missing_pair = not all(visible)
        if not any(visible):
            event.features = None
        return [self.encode(item,event.key) for item in items]
