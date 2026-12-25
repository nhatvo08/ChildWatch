"""Read an immutable third-party RWF mirror. Local research only, no re-encoding."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen

import cv2

from src.ops.lab import RUN

REPO = "A1mal/RWF-2000-Dataset"
REV = "643fe417947d4265fcfaef407332468709728aa8"
ROOT = RUN/"data-v2"
INDEX = ROOT/"rwf-index.json"
CACHE = ROOT/"incoming"


def get(url):
    for i in range(4):
        try:
            with urlopen(url,timeout=35) as r:
                return r.read(32*1024*1024)
        except OSError:
            if i==3:
                raise
            sleep(1+i)


def entry(row):
    path = PurePosixPath(row["path"])
    parts = path.parts
    if (len(parts)!=5 or parts[:2]!=("data","RWF-2000 Sliced")
            or parts[2] not in ("train","val") or parts[3] not in ("Fight","NonFight")
            or path.suffix.lower()!=".avi" or "\\" in row["path"]):
        raise ValueError("Đường dẫn RWF không phù hợp")
    key = path.stem.rsplit("_",1)[0]
    sha = row["lfs"]["oid"] if "lfs" in row else row["oid"]
    if len(sha) not in (40,64) or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Thiếu mã kiểm tra")
    return dict(group="rwf/"+key,y=int(parts[3]=="Fight"),path=str(path),
                origin=parts[2],sha=sha,size=row["size"])


def verify(info,data):
    digest = (hashlib.sha256(data) if len(info["sha"])==64 else
              hashlib.sha1(f"blob {len(data)}\0".encode()+data))
    if len(data)!=info["size"] or digest.hexdigest()!=info["sha"]:
        raise ValueError("Video không khớp danh mục")


def catalog():
    def part(name):
        path = quote("data/RWF-2000 Sliced/"+name)
        raw = get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{path}")
        return [entry(row) for row in json.loads(raw)]
    with ThreadPoolExecutor(4) as pool:
        chunks = list(pool.map(part,["train/Fight","train/NonFight","val/Fight","val/NonFight"]))
    if list(map(len,chunks))!=[800,800,200,200]:
        raise ValueError("Thiếu dữ liệu trong danh mục RWF")
    ROOT.mkdir(exist_ok=True,parents=True)
    INDEX.write_text(json.dumps(dict(revision=REV,rows=sum(chunks,[]))),encoding="utf8")


def read_catalog():
    doc = json.loads(INDEX.read_text("utf8"))
    if doc["revision"]!=REV or len(doc["rows"])!=2000:
        raise ValueError("Sai phiên bản danh mục RWF")
    return doc["rows"]


def download(row):
    sha = row["sha"]
    if len(sha) not in (40,64) or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Mã tệp không hợp lệ")
    CACHE.mkdir(exist_ok=True,parents=True)
    dst = CACHE/(sha+".avi")
    data = dst.read_bytes() if dst.exists() else get(
        f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"+quote(row["path"]))
    verify(row,data)
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
    return dst


def probe(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while cap.read()[0]:
            count += 1
        if not 8<=fps<=120 or count/fps<3.2 or count<cap.get(cv2.CAP_PROP_FRAME_COUNT)-1:
            raise ValueError(f"Video thiếu khung {path.name}")
        return dict(fps=fps,frames=count,duration=count/fps)
    finally:
        cap.release()


if __name__=="__main__":
    catalog()
    rows = read_catalog()
    for y in (0,1):
        print("RWF",y,probe(download(next(r for r in rows if r["y"]==y))))
