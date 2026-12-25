"""Restore exactly the research clips in the frozen manifest on an authorized PC."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote

from src.ingest import rwf,sources
from src.ingest.manifest import FOLDERS,load,validate,write
from src.ingest.audit import audit,validate_report
from src.ops.lab import DATA,ROOT
from src.temporal.feedback import index_sources

FROZEN = ROOT/"configs/sources.v2.jsonl"


def records():
    pool = {r["path"]:r for r in rwf.read_catalog()}
    pairs = []
    for line in FROZEN.read_text("utf8").splitlines():
        row = json.loads(line)
        key = row.pop("reference")
        if row["source"]=="AIRTLab":
            if not re.fullmatch(r"raw/violence-detection-dataset/violent/cam[12]/[0-9]+\.mp4",key):
                raise ValueError("Đường dẫn AIRTLab không hợp lệ")
            url = f"https://raw.githubusercontent.com/{sources.REPO}/{sources.REV}/"+key[4:]
        else:
            ref = pool[key]
            if (not key.startswith("data/RWF-2000 Sliced/") or ".." in Path(key).parts
                    or any(row[k]!=ref[k] for k in ("group","y","origin","sha"))):
                raise ValueError("Sai nguồn RWF")
            url = f"https://huggingface.co/datasets/{rwf.REPO}/resolve/{rwf.REV}/"+quote(key)
        pairs.append((row,url))
    validate([r for r,_ in pairs])
    return pairs


def restore():
    if not rwf.INDEX.exists():
        rwf.catalog()
    pairs = records()
    if DATA.exists():
        current = load()
        if current!=[r for r,_ in pairs]:
            raise ValueError("Bộ dữ liệu đang dùng khác danh mục, dừng để tránh ghi đè")
        validate_report(current)
        print("Verified",len(current))
        return
    with TemporaryDirectory(dir=rwf.ROOT) as temp:
        stage = Path(temp)/"datasets"
        for folder in FOLDERS:
            (stage/folder).mkdir(parents=True)

        def retrieve(pair):
            row,url = pair
            video = rwf.get(url)
            if hashlib.sha256(video).hexdigest()!=row["sha"]:
                raise ValueError(f"Sai mã video {row['file']}")
            dst = stage/row["file"]
            dst.write_bytes(video)
            rwf.probe(dst)
            return row

        with ThreadPoolExecutor(3) as pool:
            write(stage,list(pool.map(retrieve,pairs)))
        audit(stage)
        if DATA.exists():
            raise FileExistsError(DATA)
        stage.rename(DATA)
    index_sources()


if __name__=="__main__":
    restore()
