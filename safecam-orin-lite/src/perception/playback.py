"""Bounded background video decoding and batched Pose inference for smooth PC playback."""
from collections import deque
from queue import Empty,Full,Queue
from threading import Event,Thread,current_thread

import numpy as np

from src.perception.detail import detect_batch


def detect_batches(frames,pose,batch_size=4,activity=None,state=None):
    """Yield causal batches of (timestamp, frame, detections) without dropping frames."""
    if batch_size<1:
        raise ValueError("Cỡ lô phải lớn hơn 0")
    activity = np.zeros((2,2)) if activity is None else activity
    state = {} if state is None else state
    try:
        batch = []
        for item in frames:
            batch.append(item)
            if len(batch)>=batch_size:
                times = [t for t,_ in batch]
                images = [img for _,img in batch]
                boxes = detect_batch(pose,images,activity,state)
                yield list(zip(times,images,boxes))
                batch = []
        if batch:
            times = [t for t,_ in batch]
            images = [img for _,img in batch]
            boxes = detect_batch(pose,images,activity,state)
            yield list(zip(times,images,boxes))
    finally:
        close = getattr(frames,"close",None)
        if callable(close):
            close()


class Buffered:
    """Prefetch bounded batches on a background thread. Order-preserving and idempotent to close."""

    def __init__(self,batches,maxsize=2):
        if maxsize<1:
            raise ValueError("Kích thước hàng đợi phải lớn hơn 0")
        self._batches = batches
        self._queue = Queue(maxsize=maxsize)
        self._pending = deque()
        self._stop = Event()
        self._closed = False
        self._thread = Thread(target=self._run,name="Playback",daemon=True)
        self._thread.start()

    def _put(self,item):
        while not self._stop.is_set():
            try:
                self._queue.put(item,timeout=.05)
                return True
            except Full:
                continue
        return False

    def _run(self):
        try:
            for batch in self._batches:
                if self._stop.is_set():
                    break
                if batch and not self._put(("batch",batch)):
                    break
            else:
                self._put(("done",None))
        except Exception as exc:
            self._put(("error",exc))
        finally:
            close = getattr(self._batches,"close",None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            if self._stop.is_set():
                try:
                    self._queue.put_nowait(("done",None))
                except Full:
                    pass

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        while not self._pending:
            kind,payload = self._queue.get()
            if kind=="batch":
                self._pending.extend(payload)
            elif kind=="error":
                self.close()
                raise payload
            else:
                self.close()
                raise StopIteration
        return self._pending.popleft()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._pending.clear()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                break
        if self._thread.is_alive() and self._thread is not current_thread():
            self._thread.join(timeout=5.)
