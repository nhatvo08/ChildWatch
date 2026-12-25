"""Perceptual dHash leakage checker across train/val/test video splits."""
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np

from src.ingest.manifest import load
from src.ops.lab import DATA


def dhash(image,hash_size=8):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    resized = cv2.resize(gray,(hash_size+1,hash_size),interpolation=cv2.INTER_AREA)
    bits = (resized[:,1:]>resized[:,:-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value<<1)|int(bit)
    return value


def hamming(a,b):
    return int((a^b).bit_count())


def video_signature(path: Path,samples=3):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Không mở được video: {path.name}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = np.linspace(0,max(0,total-1),samples).round().astype(int) if total>0 else [0]
        hashes = []
        for idx in targets:
            if total>0:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
            ok,frame = cap.read()
            if ok and frame is not None:
                hashes.append(dhash(frame))
        if not hashes:
            raise ValueError(f"Video rỗng: {path.name}")
        return tuple(hashes)
    finally:
        cap.release()


def check_split_leakage(rows=None,root=DATA,max_distance=4):
    """Return pairs of videos in different splits whose frame dHash Hamming distance <= max_distance."""
    rows = load(root) if rows is None else rows
    sigs = [(r["split"],r["file"],video_signature(Path(root)/r["file"])) for r in rows]
    leaks = []
    for (sp_a,file_a,ha),(sp_b,file_b,hb) in combinations(sigs,2):
        if sp_a==sp_b:
            continue
        dist = min(hamming(x,y) for x in ha for y in hb)
        if dist<=max_distance:
            leaks.append(dict(split_a=sp_a,file_a=file_a,split_b=sp_b,file_b=file_b,distance=dist))
    return leaks


if __name__=="__main__":
    found = check_split_leakage()
    print(f"Cross-split dHash leaks (<=4): {len(found)}")
    for item in found[:10]:
        print(" ",item)
