"""One optional extra Pose pass for small, crowded targets on the PC."""
import cv2
import numpy as np
from src.perception.pose import Person


def merge(base,details):
    result = list(base)
    for p in sorted(details,key=lambda d:-d.confidence):
        if p.confidence<.3:
            continue
        a = p.box
        boxes = np.stack([q.box for q in result]) if result else np.empty((0,4))
        intersection = (np.minimum(boxes[:,2:],a[2:])-np.maximum(boxes[:,:2],a[:2])).clip(0).prod(1)
        area = (boxes[:,2:]-boxes[:,:2]).prod(1)
        own = np.prod(a[2:]-a[:2])
        iou = intersection/np.maximum(area+own-intersection,1)
        if len(iou) and iou.max()>.40:
            i = int(iou.argmax())
            if p.confidence>result[i].confidence:
                result[i] = p
        elif not np.any(intersection>.7*np.minimum(area,own)):
            result.append(p)
    return result


def choose_quadrant(base,activity=None,state=None):
    if len(base)<7:
        if activity is not None:
            activity *= .75
        if state is not None:
            state.update(quad=None,hold=0,challenger=None,streak=0)
        return None
    # Prefer a single quadrant with several small people. Never use a fixed ROI.
    votes = np.zeros((2,2))
    for p in base:
        x,y,r,b = p.box
        # Regions cutting through people are poor candidates for a second pass.
        if b-y<125 and not (y<192<b or x<336<r):
            votes[int(y>=192),int(x>=336)] += 1.5 if p.confidence<.45 else 1.
    if activity is not None:
        activity *= .85
        activity += .15*votes
        scores = activity+.25*votes
    else:
        scores = votes
    prev = None if state is None else state.get("quad")
    if scores.max()<2.5:
        if state is not None:
            if prev is not None and scores[prev]>=1.8 and state.get("hold",0)<24:
                state["hold"] = state.get("hold",0)+1
                state["streak"] = 0
                return prev
            state.update(quad=None,hold=0,challenger=None,streak=0)
        return None
    if state is None or prev is None:
        best = tuple(int(i) for i in np.unravel_index(scores.argmax(),scores.shape))
        if state is not None:
            state.update(quad=best,hold=1,challenger=None,streak=0)
        return best
    # Evaluate switching on smoothed activity so 1-2 frame dips cannot cause ping-pong.
    basis = scores if activity is None else activity
    best = tuple(int(i) for i in np.unravel_index(basis.argmax(),basis.shape))
    if best==prev or (basis[prev]>=2.0 and basis[best]<=basis[prev]*1.15):
        state["hold"] = state.get("hold",0)+1
        state["challenger"] = None
        state["streak"] = 0
        return prev
    if state.get("challenger")==best:
        state["streak"] = state.get("streak",0)+1
    else:
        state["challenger"] = best
        state["streak"] = 1
    if state.get("hold",0)>=18 and state["streak"]>=5:
        state.update(quad=best,hold=1,challenger=None,streak=0)
        return best
    state["hold"] = state.get("hold",0)+1
    return prev


def _extract_extra(detections,x,y):
    extra = []
    for p in detections:
        a,b,c,d = p.box
        if ((x and a<5) or (y and b<5) or (not x and c>667) or (not y and d>379)):
            continue
        joints = p.joints.copy()
        joints[:,:2] = joints[:,:2]*.5+[x,y]
        box = p.box*.5+np.float32([x,y,x,y])
        extra.append(Person(box,p.confidence,joints))
    return extra


def detect_frame(pose,frame,activity=None,state=None):
    base = pose(frame)
    quad = choose_quadrant(base,activity,state)
    if quad is None:
        return base
    row,col = quad
    x,y = int(col)*336,int(row)*192
    region = cv2.resize(frame[y:y+192,x:x+336],(672,384))
    return merge(base,_extract_extra(pose(region),x,y))


def detect_batch(pose,frames,activity=None,state=None):
    bases = pose.batch(frames)
    crops = []
    for index,(frame,base) in enumerate(zip(frames,bases)):
        quad = choose_quadrant(base,activity,state)
        if quad is None:
            continue
        row,col = quad
        x,y = int(col)*336,int(row)*192
        crops.append((index,x,y,cv2.resize(frame[y:y+192,x:x+336],(672,384))))
    if crops:
        zoomed = pose.batch([region for _,_,_,region in crops])
        for (index,x,y,_),detections in zip(crops,zoomed):
            bases[index] = merge(bases[index],_extract_extra(detections,x,y))
    return bases
