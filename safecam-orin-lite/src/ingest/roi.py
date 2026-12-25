"""Causal RGB ROI ring buffer for Tier 2B verification. Never writes raw frames to disk."""
from collections import deque
import cv2
import numpy as np

ROI_SIZE = 224
MAX_PAIRS = 8
MAX_SLOTS = 24
WINDOW_MAX = 4.2


def pair_crop(frame,box_a,box_b,margin=.25,size=ROI_SIZE,*,mask_background=False):
    """Crop natural RGB ROI around the dyad union box expanded by +margin, resized to size×size."""
    h,w = frame.shape[:2]
    x1 = float(min(box_a[0],box_b[0]))
    y1 = float(min(box_a[1],box_b[1]))
    x2 = float(max(box_a[2],box_b[2]))
    y2 = float(max(box_a[3],box_b[3]))
    bw,bh = max(x2-x1,8.),max(y2-y1,8.)
    pad_x,pad_y = bw*margin,bh*margin
    cx1 = max(0,int(np.floor(x1-pad_x)))
    cy1 = max(0,int(np.floor(y1-pad_y)))
    cx2 = min(w,int(np.ceil(x2+pad_x)))
    cy2 = min(h,int(np.ceil(y2+pad_y)))
    if cx2<=cx1 or cy2<=cy1:
        return np.zeros((size,size,3),np.uint8)
    source = frame
    if mask_background:
        source = np.zeros_like(frame)
        for box in (box_a,box_b):
            a,b,c,d = [int(v) for v in (max(0,box[0]),max(0,box[1]),min(w,box[2]),min(h,box[3]))]
            if c>a and d>b:
                source[b:d,a:c] = frame[b:d,a:c]
    crop = source[cy1:cy2,cx1:cx2]
    rgb = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA)


class PairROIBuffer:
    """Bounded in-RAM ROI ring per active DyadTube(min_id, max_id). Strictly causal."""

    def __init__(self,max_pairs=MAX_PAIRS,max_slots=MAX_SLOTS,size=ROI_SIZE,*,mask_background=False):
        if max_pairs<1 or max_slots<4:
            raise ValueError("Tham số bộ đệm ROI không hợp lệ")
        self.max_pairs = max_pairs
        self.max_slots = max_slots
        self.size = size
        self.mask_background = mask_background
        self.rings = {}
        self.last = None
        self.due = 0.

    def clear(self):
        self.rings.clear()
        self.last = None
        self.due = 0.

    def update(self,t,frame,people,ranked):
        if self.last is not None and (t<=self.last or t-self.last>1.):
            self.clear()
        self.last = float(t)
        if frame is None or t+1e-6<self.due:
            return
        # Store at 6 Hz so 24 slots cover 4.0 seconds cleanly (< 29 MB RAM for Top-8).
        self.due = (int(t*6+1e-6)+1)/6
        by_id = {p.track:p.box for p in people}
        active_keys = [d.key for d in ranked[:self.max_pairs]]
        allowed = set(active_keys)
        for key in list(self.rings):
            ring = self.rings[key]
            if key not in allowed and (not ring or t-ring[-1][0]>WINDOW_MAX):
                self.rings.pop(key,None)
        for d in ranked[:self.max_pairs]:
            a,b = d.key
            if a not in by_id or b not in by_id:
                continue
            roi = pair_crop(frame,by_id[a],by_id[b],size=self.size,
                            mask_background=self.mask_background)
            ring = self.rings.setdefault(d.key,deque(maxlen=self.max_slots))
            ring.append((float(t),float(d.impulse),roi))
            while ring and t-ring[0][0]>WINDOW_MAX:
                ring.popleft()
        # Enforce strict upper bound on stored pairs in RAM.
        while len(self.rings)>self.max_pairs:
            oldest = min(self.rings,key=lambda k:self.rings[k][-1][0] if self.rings[k] else -1.)
            self.rings.pop(oldest,None)

    def _causal_rows(self,key,t,window):
        ring = self.rings.get(key)
        if not ring:
            return []
        lo = t-window-1e-6
        return [item for item in ring if lo<=item[0]<=t+1e-6]

    def sample_uniform(self,key,t,frames=16,window=3.2):
        """Return float32 (3, T, H, W) in [0, 1] for VideoMAE-v2-Small, strictly causal."""
        rows = self._causal_rows(key,t,window)
        if len(rows)<2:
            return None
        times = np.array([r[0] for r in rows],dtype=np.float64)
        targets = np.linspace(max(times[0],t-window),times[-1],frames)
        indices = np.searchsorted(times,targets).clip(0,len(rows)-1)
        prev = np.maximum(indices-1,0)
        choose_prev = np.abs(times[prev]-targets)<np.abs(times[indices]-targets)
        picked = np.where(choose_prev,prev,indices)
        stack = np.stack([rows[int(i)][2] for i in picked],axis=0)  # (T, H, W, 3)
        return (stack.transpose(3,0,1,2).astype(np.float32))/255.

    def sample_segments(self,key,t,segments=4,per_segment=3,window=4.0):
        """Return float32 (S, K, 3, H, W) in [0, 1] for 4-segment ViT-Small over [t-4.0 .. t]."""
        rows = self._causal_rows(key,t,window)
        if len(rows)<2:
            return None
        seg_len = window/segments
        start = t-window
        out = []
        for s in range(segments):
            s_lo = start+s*seg_len-1e-6
            s_hi = start+(s+1)*seg_len+1e-6
            bucket = [r for r in rows if s_lo<=r[0]<=s_hi]
            if not bucket:
                mid = start+(s+.5)*seg_len
                nearest = min(rows,key=lambda r:abs(r[0]-mid))
                picked = [nearest]*per_segment
            elif per_segment==1:
                picked = [max(bucket,key=lambda r:r[1])]
            elif len(bucket)<=per_segment:
                idxs = np.linspace(0,len(bucket)-1,per_segment).round().astype(int)
                picked = [bucket[int(i)] for i in idxs]
            else:
                # Keep boundary context plus the peak-impulse frame inside the segment.
                peak_i = int(np.argmax([r[1] for r in bucket]))
                chosen = sorted({0,len(bucket)-1,peak_i})
                while len(chosen)<per_segment:
                    # Fill evenly from remaining timestamps.
                    for cand in np.linspace(0,len(bucket)-1,per_segment).round().astype(int):
                        if int(cand) not in chosen:
                            chosen.append(int(cand))
                        if len(chosen)>=per_segment:
                            break
                chosen = sorted(chosen[:per_segment])
                picked = [bucket[i] for i in chosen]
            seg_arr = np.stack([r[2] for r in picked],axis=0)  # (K, H, W, 3)
            out.append(seg_arr.transpose(0,3,1,2).astype(np.float32)/255.)
        return np.stack(out,axis=0)  # (S, K, 3, H, W)

    def bytes_used(self):
        return sum(r[2].nbytes for ring in self.rings.values() for r in ring)
