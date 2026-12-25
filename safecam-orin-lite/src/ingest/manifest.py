"""Two video folders and one versioned CSV. No split-specific copies."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import random
import re

from src.ops.lab import DATA

SAMPLE = DATA/"khong_bao_luc/KBL_010.avi"
ACTION_SAMPLE = DATA/"bao_luc/BL_020.avi"
FOLDERS = ("khong_bao_luc","bao_luc")
FIELDS = ("file","source","group","y","action","origin","sha","seconds",
          "start","end","review","scope","split")
SPLITS = {"train":42,"val":9,"test":9}


def filename(y,n,ext):
    return f"{FOLDERS[y]}/{('KBL','BL')[y]}_{n:03d}.{ext}"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def assign(records):
    """Use only RWF for validation and test, including for the older baseline."""
    rows = [dict(row,split="train") for row in records]
    rng = random.Random(731)
    for y in (0,1):
        rwf = [r for r in rows if r["source"]=="RWF-2000" and r["y"]==y]
        rwf.sort(key=lambda r:r["group"])
        rng.shuffle(rwf)
        rwf.sort(key=lambda r:r["origin"]!="val")
        for i,r in enumerate(rwf[:18]):
            r["split"] = "test" if i<9 else "val"
    return rows


def validate(rows):
    if Counter((r["y"],r["split"]) for r in rows)!=Counter(
            {(y,s):n for y in (0,1) for s,n in SPLITS.items()}):
        raise ValueError("Mỗi lớp cần 42 train, 9 val và 9 test")
    if Counter((r["source"],r["y"]) for r in rows)!={("RWF-2000",0):60,
                                                   ("RWF-2000",1):50,("AIRTLab",1):10}:
        raise ValueError("Sai phân bổ nguồn")
    for field in ("group","sha","file"):
        if len({r[field] for r in rows})!=120:
            raise ValueError(f"Trùng {field}")
    for r in rows:
        y = r["y"]
        folder = FOLDERS[y]
        prefix = ("KBL","BL")[y]
        air = r["source"]=="AIRTLab"
        ext = "mp4" if air else "avi"
        if not re.fullmatch(fr"{folder}/{prefix}_(?:00[1-9]|0[1-5][0-9]|060)\.{ext}",r["file"]):
            raise ValueError("Sai thư mục, số thứ tự hoặc nhãn")
        if (not r["group"] or not re.fullmatch("[a-f0-9]{64}",r["sha"])
                or not 0<=r["start"]<r["end"]<=r["seconds"]<=120
                or r["scope"]!="research" or r["review"]!="source"
                or r["origin"] not in ("train","val")
                or (air and r["split"]!="train")
                or (r["origin"]=="val" and r["split"]!="test")):
            raise ValueError("Sai thông tin kiểm duyệt hoặc phạm vi nguồn")


def write(root,rows):
    validate(rows)
    path = Path(root)/"manifest.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load(root=DATA,*,check_files=True):
    root = Path(root)
    with (root/"manifest.csv").open(encoding="utf-8-sig",newline="") as file:
        records = list(csv.DictReader(file))
    rows = [row | dict(y=int(row["y"]),start=float(row["start"]),end=float(row["end"]),
                       seconds=float(row["seconds"])) for row in records]
    validate(rows)
    if check_files:
        if {p.name for p in root.iterdir()} != {*FOLDERS,"manifest.csv"}:
            raise ValueError("Cần đúng hai thư mục và manifest.csv")
        expected = {root/r["file"] for r in rows}
        actual = {p for folder in FOLDERS for p in (root/folder).iterdir()}
        if actual!=expected:
            raise ValueError("Có tệp thừa hoặc thiếu")
        for r in rows:
            path = root/r["file"]
            if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink()
                    or not path.is_file() or sha(path)!=r["sha"]):
                raise ValueError(f"Video không khớp {path.name}")
    return rows
