"""Explicit retrieval + verification of AIRTLab (education/research only)."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
import re
from time import sleep
from urllib.request import urlopen

from src.ops.lab import DATA

REPO = "airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos"
REV = "1f7747e104301ccaa82ef5a2f6804b51ced1c398"
RAW = DATA / "raw"


def fetch(url):
    for i in range(4):
        try:
            with urlopen(url,timeout=100) as response:
                return response.read()
        except OSError:
            if i == 3:
                raise
            sleep(2**i)


def ensure(row):
    key = row["path"]
    dst = RAW / (key.split("/")[-1] if key.endswith(".csv") else key)
    exists = dst.exists()
    data = dst.read_bytes() if exists else fetch(f"https://raw.githubusercontent.com/{REPO}/{REV}/{key}")
    blob = f"blob {len(data)}\0".encode() + data
    if len(data) != row["size"] or sha1(blob).hexdigest() != row["sha"]:
        raise ValueError(f"Tệp không khớp nguồn AIRTLab {dst}")
    if not exists:
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(data)


def prepare():
    if (DATA/"manifest.csv").exists():
        raise ValueError("Đã dùng danh mục v2. Dùng scripts.restore_pc để kiểm tra.")
    RAW.mkdir(exist_ok=True,parents=True)
    index = RAW / "airtlab-tree.json"
    if not index.exists():
        tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
        if tree["truncated"] or tree["sha"] != REV:
            raise ValueError("Danh sách GitHub chưa đầy đủ")
        index.write_text(json.dumps(tree["tree"]),encoding="utf8")
    rows = [row for row in json.loads(index.read_text("utf-8-sig"))
            if re.fullmatch(r"violence-detection-dataset/(?:(?:non-)?violent/cam[12]/[0-9]+\.mp4|"
                            r"(?:non)?violent-action-classes\.csv)",row["path"])]
    if len({r["path"] for r in rows}) != 352:
        raise ValueError("Cần 350 video và 2 tệp nhãn")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(ensure,rows))
    print("AIRTLab OK",REV,len(rows))


if __name__ == "__main__":
    prepare()
