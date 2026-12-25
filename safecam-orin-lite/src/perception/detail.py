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


def detect_frame(pose,frame,activity=None):
    base = pose(frame)
    if len(base)<7:
        if activity is not None:
            activity *= .75
        return base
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
        votes = activity+.25*votes
    if votes.max()<2.5:
        return base
    row,col = np.unravel_index(votes.argmax(),votes.shape)
    x,y = int(col)*336,int(row)*192
    region = cv2.resize(frame[y:y+192,x:x+336],(672,384))
    extra = []
    for p in pose(region):
        a,b,c,d = p.box
        if ((x and a<5) or (y and b<5) or (not x and c>667) or (not y and d>379)):
            continue
        joints = p.joints.copy()
        joints[:,:2] = joints[:,:2]*.5+[x,y]
        box = p.box*.5+np.float32([x,y,x,y])
        extra.append(Person(box,p.confidence,joints))
    return merge(base,extra)
