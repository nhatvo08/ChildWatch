"""GMDCSA-24 v2.1, Ekram Alam et al., https://doi.org/10.5281/zenodo.13354453.
Download fixed evaluation examples to a temporary directory. No media is retained.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

import cv2
from src.ingest.rwf import ROOT,get
from src.perception.pose import Pose,read_video
from src.perception.tracking import Tracker
from src.temporal.fall import Falls

REV = "5abac7693229900cf80f722e878fbb119211fc1c"
REPO = "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos"
CASES = [(1,1,1),(2,1,1),(2,1,2),(3,1,3),(4,1,1),
         (1,0,1),(2,0,1),(3,0,1),(3,0,2),(4,0,2)]


def main():
    cv2.setNumThreads(1)
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    blobs = {r["path"]:r for r in tree["tree"]}
    pose = Pose()
    rows = []
    with TemporaryDirectory() as tmp:
        def fetch(item):
            actor,label,num = item
            group = "Fall" if label else "ADL"
            key = f"Subject {actor}/{group}/{num:02d}.mp4"
            size = blobs[key]["size"]
            if size>100*1024*1024:
                raise ValueError("Video quá lớn")
            url = f"https://raw.githubusercontent.com/{REPO}/{REV}/"+quote(key)
            for attempt in range(3):
                try:
                    with urlopen(url,timeout=60) as response:
                        payload = response.read(size+1)
                    if (len(payload)==size and
                            hashlib.sha1(f"blob {size}\0".encode()+payload).hexdigest()==blobs[key]["sha"]):
                        break
                except OSError:
                    if attempt==2:
                        raise
            else:
                raise ValueError(f"Mã video không khớp {key} {len(payload)}/{size}")
            dst = Path(tmp)/f"{actor}_{group}_{num}.mp4"
            dst.write_bytes(payload)
            return dst,label

        with ThreadPoolExecutor(3) as pool:
            for path,y in pool.map(fetch,CASES):
                tracker,falls = Tracker(12),Falls()
                events = []
                frames = list(read_video(path))
                for offset in range(0,len(frames),8):
                    batch = frames[offset:offset+8]
                    for (t,_),boxes in zip(batch,pose.batch([image for _,image in batch])):
                        events.extend(falls.step(t,tracker.update(t,boxes)))
                rows.append(dict(clip=path.name,y=y,events=len(events)))
                print(rows[-1],flush=True)
    (ROOT/"falls.json").write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
