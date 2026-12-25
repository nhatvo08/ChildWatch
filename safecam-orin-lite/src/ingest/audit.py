"""Reject duplicate cameras and near-identical scenes before swapping video sets."""
from collections import Counter
from itertools import combinations
import json
import cv2
from src.ingest.manifest import load,sha
from src.ingest.rwf import ROOT,read_catalog
from src.temporal.dataset import digest

REPORT = ROOT/"overlap.json"


def validate_report(rows,report=None):
    report = report or json.loads(REPORT.read_text("utf8"))
    hashes = report["hashes"]
    if set(hashes)!={r["sha"] for r in rows}:
        raise ValueError("Phải kiểm tra lại bộ dữ liệu sau thay đổi")
    pool = read_catalog()
    counts = Counter(r["sha"] for r in pool)
    aliases = {r["group"] for r in pool if counts[r["sha"]]>1}
    if any(r["group"] in aliases for r in rows):
        raise ValueError("Nguồn có nhiều mã trùng")
    for a,b in combinations(rows,2):
        if any((d^s).bit_count()<=3 and (p^t).bit_count()<=3
               for d,p in hashes[a["sha"]] for s,t in hashes[b["sha"]]):
            raise ValueError(f"Cảnh gần trùng {a['file']} và {b['file']}")


def audit(root):
    rows = load(root)
    hashes = {}
    for row in rows:
        cap = cv2.VideoCapture(str(root/row["file"]))
        try:
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            targets = {int((length-1)*q) for q in (.1,.3,.5,.7,.9)}
            values = []
            for i in range(length):
                if not cap.grab():
                    raise ValueError("Khung video bị hỏng")
                if i in targets:
                    ok,image = cap.retrieve()
                    if not ok:
                        raise ValueError("Không đọc được ảnh")
                    values.append(digest(image))
            if len(values)!=5:
                raise ValueError("Thiếu khung đối chiếu")
            hashes[row["sha"]] = values
        finally:
            cap.release()
    report = dict(hashes=hashes,manifest=sha(root/"manifest.csv"),actor_disjoint=False)
    validate_report(rows,report)
    REPORT.write_text(json.dumps(report),encoding="utf8")
    print(len(rows),"sources, 5 signatures each, no matched pairs")
