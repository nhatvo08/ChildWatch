"""Assemble a local staging set from verified files and source labels."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
import shutil
import cv2

from src.ops.lab import DATA
from src.ingest.manifest import FOLDERS,assign,filename,load,sha,write
from src.ingest.rwf import ROOT,download,probe,read_catalog
from src.ingest.objects import AUDIT,inspect
from src.perception.pose import Pose

STAGE = ROOT/"staging"
SELECTION = ROOT/"selection.json"


def active_root():
    return DATA if (DATA/"manifest.csv").is_file() else STAGE


def fetch(row):
    try:
        return download(row)
    except (OSError,ValueError) as exc:
        print("Unavailable",row["sha"][:10],type(exc).__name__,flush=True)
        return None


def collect():
    if (DATA/"manifest.csv").exists():
        raise ValueError("Bộ dữ liệu mới đã được cài")
    for folder in FOLDERS:
        (STAGE/folder).mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    pose = Pose()
    rng = random.Random(731)
    rows,provenance = [],{}
    used,files = set(),set()
    slots = Counter()

    def add(path,row,quality):
        y = row["y"]
        digest = sha(path)
        if row["group"] in used or digest in files:
            return False
        if digest!=row["sha"]:
            raise ValueError("Mã tệp thay đổi")
        info = probe(path)
        air = row["group"].startswith("air/")
        rel = filename(y,slots[y]+1,path.suffix[1:])
        source = "AIRTLab" if air else "RWF-2000"
        tags = ",".join(row["tags"]) if air else ("Fight" if y else "NonFight")
        data = dict(file=rel,source=source,group=row["group"],y=y,action=tags,
                    origin=row["origin"],sha=digest,seconds=info["duration"],start=0,
                    end=info["duration"],review="source",scope="research")
        shutil.copyfile(path,STAGE/rel)
        rows.append(data)
        used.add(data["group"])
        files.add(digest)
        slots[y]+=1
        provenance[digest] = dict(info=info,quality=quality,reference=row["path"])
        return True

    for item in json.loads(AUDIT.read_text("utf8"))["selected"]:
        add(DATA/item["path"],item | dict(y=1,origin="train"),item["quality"])
    pool = read_catalog()
    counts = Counter(r["sha"] for r in pool)
    aliases = {r["group"] for r in pool if counts[r["sha"]]>1}
    cache_file = ROOT/"screening.json"
    cache = json.loads(cache_file.read_text("utf8")) if cache_file.exists() else {}
    with ThreadPoolExecutor(5) as workers:
        for split,y,limit in [("val",1,9),("val",0,9),("train",1,41),("train",0,51)]:
            candidates = [r for r in pool if r["origin"]==split and r["y"]==y
                          and len(r["sha"])==64 and 105000<=r["size"]<=4000000]
            rng.shuffle(candidates)
            batch = []
            n = 0
            seen = used | aliases
            for row in candidates:
                if row["group"] in seen or row["sha"] in files:
                    continue
                seen.add(row["group"])
                batch.append(row)
            print("Start",split,y,limit,flush=True)
            step = 6
            for i in range(0,len(batch),step):
                group = batch[i:i+step]
                for row,path in zip(group,workers.map(fetch,group)):
                    if not path:
                        continue
                    key = row["sha"]
                    if key not in cache:
                        cache[key] = inspect(path,pose)
                        cache_file.write_text(json.dumps(cache),encoding="utf8")
                    score = cache[key]["quality"]
                    if score<.5:
                        continue
                    try:
                        n += int(add(path,row,score))
                    except ValueError as exc:
                        print(exc)
                    if n==limit:
                        break
                print(split,y,n,"of",limit,"screened",len(cache),flush=True)
                if n==limit:
                    break
            if n!=limit:
                raise ValueError("Không đủ cặp người hợp lệ")
    write(STAGE,assign(rows))
    SELECTION.write_text(json.dumps(provenance,indent=2),encoding="utf8")
    print("Verified",len(load(STAGE)),slots)


if __name__=="__main__":
    collect()
