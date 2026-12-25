"""Gate for future, consented recordings. AIRTLab cannot pass this gate."""
from itertools import combinations


def verify_locked(records):
    if set(row["split"] for row in records) != {"train","val","test"}:
        raise ValueError("Cần cả ba tập")
    for row in records:
        if not all(row.get(k) for k in ("actors","corridor","session","signatures","source")):
            raise ValueError("Thiếu metadata")
        if row.get("consent") is not True or row.get("group") != "A":
            raise ValueError("Thiếu đồng thuận hoặc sai nhóm dữ liệu")
    for a,b in combinations(records,2):
        if a["split"] == b["split"]:
            continue
        if (set(a["actors"]) & set(b["actors"])
                or any(a[k] == b[k] for k in ("corridor","session","source"))
                or any((d^s).bit_count() <= 3 and (p^t).bit_count() <= 3
                       for d,p in a["signatures"] for s,t in b["signatures"])):
            raise ValueError("Phát hiện nguy cơ trùng dữ liệu giữa các tập")
