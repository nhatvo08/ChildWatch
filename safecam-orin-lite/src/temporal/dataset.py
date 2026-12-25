"""Research-only RWF and AIRTLab pilot. Clip labels are weak supervision, never human feedback."""
from collections import Counter
from itertools import combinations
import json
import random

import cv2
import numpy as np

from src.ops.lab import DATA
from src.ingest.rwf import ROOT
from src.ingest.manifest import load,sha
from src.perception.pose import Pose, read_video
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs, tensor

CORPUS = ROOT/"rwf-air.npz"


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


def extract(path,pose):
    tracker,pairs = Tracker(10),Pairs()
    frames = list(read_video(path,10))
    candidates = {}
    for i in range(0,len(frames),8):
        chunk = frames[i:i+8]
        for (t,_),boxes in zip(chunk,pose.batch([im for _,im in chunk])):
            tracks = tracker.update(t,boxes)
            for d in pairs.step(t,tracks):
                if len(d.history)<9 or d.distance>3:
                    continue
                x = tensor(d.history)
                if (x[2]>.25).mean(axis=(0,1)).min()<.16:
                    continue
                # Same selection on either label. Scores here are only pair ranking.
                priority = min(d.impulse,8)+2/(d.distance+.4)+len(d.history)*.15
                candidates.setdefault(d.key,[]).append((priority,t,x))
    if not candidates:
        return []
    key = max(candidates,key=lambda pair:sum(v[0] for v in candidates[pair]))
    best = []
    for _,t,x in sorted(candidates[key],key=lambda row:-row[0]):
        if all(abs(t-prev)>=.5 for prev,_,_ in best):
            best.append((t,key,x))
        if len(best)==3:
            break
    return best


def build():
    from src.ingest.audit import REPORT,validate_report
    rows = load()
    validate_report(rows)
    cv2.setNumThreads(1)
    pose = Pose()
    cache = ROOT/"skeleton-v2"
    cache.mkdir(exist_ok=True,parents=True)
    samples,coverage = [],{}
    for i,row in enumerate(rows):
        file = cache/(row["sha"]+".npz")
        if not file.is_file():
            results = extract(DATA/row["file"],pose)
            temp = file.with_suffix(".tmp.npz")
            np.savez(temp,t=[v[0] for v in results],pair=[v[1] for v in results],
                     x=[v[2] for v in results])
            temp.replace(file)
        with np.load(file,allow_pickle=False) as ds:
            group = row["group"]
            coverage[group] = len(ds["t"])
            samples.extend((x,row["y"],group,row["split"],t,pair)
                           for t,pair,x in zip(ds["t"],ds["pair"],ds["x"]))
        if (i+1)%10==0:
            print(i+1,"clips",len(samples),"windows",sum(bool(c) for c in coverage.values()),"usable",flush=True)
    x,y,g,s,t,ids = zip(*samples)
    if len(Counter(zip(s,y)))!=6:
        raise ValueError("Có tập thiếu một trong hai nhãn")
    np.savez(CORPUS,x=x,y=y,group=g,split=s,time=t,pair=ids)
    hashes = json.loads(REPORT.read_text("utf8"))["hashes"]
    report = dict(source="RWF-2000 + AIRTLab",scope="research only",manifest=sha(DATA/"manifest.csv"),
                  actor_disjoint=False,corridor_disjoint=False,coverage=coverage,
                  split={r["group"]:r["split"] for r in rows},
                  signatures={r["group"]:hashes[r["sha"]] for r in rows})
    CORPUS.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(Counter(zip(s,y)),Counter((r["split"],r["y"]) for r in rows if coverage[r["group"]]))


if __name__=="__main__":
    build()
