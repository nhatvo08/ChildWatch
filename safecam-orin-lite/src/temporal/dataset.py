"""Research-only AIRTLab pilot. Clip labels are weak supervision, never human feedback."""
from collections import Counter
from itertools import combinations
import json
import random

import cv2
import numpy as np

from src.ops.lab import DATA,RUN
from src.perception.pose import Pose, read_video
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs, tensor

RAW = DATA / "raw"
BASE = RAW / "violence-detection-dataset"
CORPUS = RUN / "data-v2/previous/airtlab.npz"


def digest(frame):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    area = cv2.INTER_AREA
    small = cv2.resize(gray,(9,8),interpolation=area)
    d = small[:,1:] > small[:,:-1]
    low = cv2.dct(cv2.resize(gray,(32,32),interpolation=area).astype(np.float32))[:8,:8]
    p = low > np.median(low)
    return tuple(int.from_bytes(np.packbits(a).tobytes(),"big") for a in (d,p))


def partition(signatures):
    # Each key includes both cameras. Merge components before seeded splitting.
    keys = sorted(signatures)
    components = {k:k for k in keys}
    for a,b in combinations(keys,2):
        if any((d^s).bit_count() <= 3 and (p^t).bit_count() <= 3
               for d,p in signatures[a] for s,t in signatures[b]):
            old,new = components[b],components[a]
            components = {k:new if v == old else v for k,v in components.items()}
    labels = {}
    rng = random.Random(731)
    for y in "01":
        groups = sorted({v for v in components.values() if v.startswith(y+"/")})
        rng.shuffle(groups)
        n = max(1,round(.15*len(groups)))
        for i,g in enumerate(groups):
            labels[g] = "test" if i<n else "val" if i<2*n else "train"
    return {k:labels[v] for k,v in components.items()}


def sources():
    for y,name in enumerate(("non-violent","violent")):
        path = RAW / (name.replace("-","")+"-action-classes.csv")
        for line in path.read_text(encoding="utf-8-sig").splitlines()[1:]:
            file,tags = line.strip().split(";")
            if set(tags.split(",")) & {"club","gunshot","stab"}:
                continue
            for view in ("cam1","cam2"):
                yield f"{y}/{int(file[:-4])}",view,BASE/name/view/file,tags


def extract(path,pose):
    tracker,pairs = Tracker(10),Pairs()
    # Central 4 s bound compute and avoid long static introductions.
    reader = cv2.VideoCapture(str(path))
    duration = reader.get(cv2.CAP_PROP_FRAME_COUNT)/reader.get(cv2.CAP_PROP_FPS)
    reader.release()
    start = max(0,duration/2-2)
    frames = [(t,f) for t,f in read_video(path,10) if start <= t < start+4]
    if not frames:
        raise ValueError(path)
    sig = [digest(frames[round((len(frames)-1)*q)][1]) for q in (.2,.5,.8)]
    candidates = {}
    for i in range(0,len(frames),8):
        chunk = frames[i:i+8]
        for (t,_),boxes in zip(chunk,pose.batch([im for _,im in chunk])):
            tracks = tracker.update(t,boxes)
            for d in pairs.step(t,tracks):
                if len(d.history) < 10 or d.distance > 3:
                    continue
                x = tensor(d.history)
                if (x[2]>.25).mean() < .20:
                    continue
                score = min(d.impulse,8) + 2/(d.distance+.4) + len(d.history)*.15
                candidates.setdefault(d.key,[]).append((score,t,x))
    # Assign the scene label only to the dominant interaction. Reject close ties.
    ranked = sorted(candidates.values(), key=lambda seq:sum(s for s,_,_ in seq),reverse=True)
    if not ranked or (len(ranked)>1 and sum(r[0] for r in ranked[1]) >
                      .8*sum(r[0] for r in ranked[0])):
        return [],sig
    best = []
    for _,t,x in sorted(ranked[0],key=lambda row:-row[0]):
        if all(abs(t-prev)>=.5 for prev,_ in best):
            best.append((t,x))
        if len(best)==3:
            break
    return [x for _,x in best],sig


def build():
    cache = CORPUS.parent / "views-fp32"
    cache.mkdir(exist_ok=True,parents=True)
    pose = Pose()
    samples,signatures,log = [],{},[]
    jobs = list(sources())
    for i,(group,cam,path,tags) in enumerate(jobs):
        target = cache / (group.replace("/","-")+"-"+cam+".npz")
        if not target.exists():
            xs,sig = extract(path,pose)
            temp = target.with_suffix(".tmp.npz")
            np.savez(temp,x=xs,sig=np.array(sig,dtype=np.uint64))
            temp.replace(target)
        with np.load(target,allow_pickle=False) as saved:
            signatures.setdefault(group,[]).extend(saved["sig"].tolist())
            rows = saved["x"]
            samples.extend((x,int(group[0]),group,cam) for x in rows)
            log.append(dict(group=group,view=cam,actions=tags,windows=len(rows)))
        if i%10==0:
            print(i+1,len(jobs),"views",len(samples),"windows",flush=True)
    split = partition(signatures)
    x,y,g,c = zip(*samples)
    names = [split[k] for k in g]
    np.savez(CORPUS,x=x,y=y,group=g,view=c,split=names)
    report = dict(source="AIRTLab B",scope="research only",actor_disjoint=False,
                  corridor_disjoint=False,views=log,split=split,signatures=signatures)
    CORPUS.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(len(jobs),"views",len(set(g)),"scenes",Counter(zip(names,y)))


if __name__ == "__main__":
    build()
