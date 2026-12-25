"""One-time AIRTLab review before replacing the original video corpus."""
import hashlib
import json

import cv2
import numpy as np

from src.ingest.rwf import ROOT
from src.ops.lab import DATA
from src.perception.pose import Pose

AUDIT = ROOT/"objects.json"
RAW = DATA/"raw"


def candidates():
    for line in (RAW/"violent-action-classes.csv").read_text("utf-8-sig").splitlines()[1:]:
        name,labels = line.split(";")
        tags = labels.split(",")
        if not set(tags) & {"club","stab","gunshot"}:
            continue
        for camera in ("cam1","cam2"):
            file = RAW/"violence-detection-dataset/violent"/camera/name
            yield file,dict(tags=tags,group="air/"+file.stem,path=file.relative_to(DATA).as_posix(),
                            camera=camera,sha=hashlib.sha256(file.read_bytes()).hexdigest())


def inspect(path,pose):
    reader = cv2.VideoCapture(str(path))
    try:
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = reader.get(cv2.CAP_PROP_FPS)
        frames = []
        targets = set(np.linspace(count*.15,count*.85,6).astype(int))
        index = 0
        while reader.grab():
            if index in targets:
                ok,frame = reader.retrieve()
                if ok:
                    frames.append(cv2.resize(frame,(672,384)))
            index += 1
    finally:
        reader.release()
    if len(frames)!=6 or fps<=0 or index<count-1:
        return dict(quality=0,rank=0)
    counts = [sum(p.confidence>=.4 and min(p.joints[[5,6,11,12],2])>=.25 for p in people)
              for people in pose.batch(frames)]
    counts = list(map(int,counts))
    quality = sum(c>=2 for c in counts)/6
    return dict(quality=quality,rank=quality+counts.count(2)/6,
                seconds=count/fps,counts=counts)


def build():
    ROOT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    pose = Pose()
    rows = []
    for i,(file,row) in enumerate(candidates()):
        rows.append(row | inspect(file,pose))
        if i%30==29:
            print("Checked",i+1,flush=True)
    chosen = []
    for tag,limit in (("stab",3),("club",7)):
        seen = {r["group"] for r in chosen}
        for row in sorted(rows,key=lambda r:-r["rank"]):
            tags = set(row["tags"])
            if (tag not in tags or "gunshot" in tags or row["group"] in seen or row["quality"]<.5
                    or row.get("seconds",0)<3.2 or not tags & {"fight","punch","push","kick","choke","slap"}):
                continue
            chosen.append(row)
            seen.add(row["group"])
            limit -= 1
            if not limit:
                break
        if limit:
            raise ValueError("Chưa đủ cảnh AIRTLab có cặp hợp lệ")
    AUDIT.write_text(json.dumps(dict(examined=rows,selected=chosen),indent=2),encoding="utf8")
    print([(r["group"],r["camera"],r["quality"]) for r in chosen])


if __name__=="__main__":
    build()
