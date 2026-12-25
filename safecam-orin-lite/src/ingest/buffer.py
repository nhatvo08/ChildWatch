from collections import deque
import cv2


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
