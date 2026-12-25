"""Explicit, revocable PC research dataset. No automatic promotion."""
from base64 import b64decode
from io import BytesIO
import hashlib
import sys
import time
import numpy as np
import torch

from src.temporal.dataset import CORPUS
from src.ingest.rwf import ROOT
from src.ingest.manifest import load
from src.notify.store import Vault,decode,encode,protect
from src.temporal.train import load_model,augment

INDEX = ROOT/"excluded.txt"


def index_sources(extra=()):
    signatures = set(INDEX.read_text().splitlines()) if INDEX.exists() else set()
    signatures.update(row["sha"] for row in load())
    signatures.update(extra)
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text("\n".join(sorted(signatures)))
    tmp.replace(INDEX)
    print("Excluded",len(signatures),"research sources")


def sample(r):
    if r.get("channel")=="F" or not r["features"] or r["decision"] not in ("yes","no") or len(r["pair"])!=2:
        raise ValueError("Cần kết quả rõ ràng và cửa sổ của một cặp")
    x = np.frombuffer(b64decode(r["features"],validate=True),"<f4").reshape(7,48,17,2)
    if (not np.isfinite(x).all() or np.abs(x).max()>20 or
            (x[2]>=.25).mean(axis=(0,1)).min()<.20):
        raise ValueError("Thiếu dữ liệu khớp tin cậy")
    return x,int(r["decision"]=="yes")


def approve(v,key,permission,quality):
    if permission is not True or quality is not True:
        raise ValueError("Cần duyệt quyền sử dụng và chất lượng")
    if not INDEX.is_file():
        raise ValueError("Cần chạy src.temporal.feedback index trước khi duyệt")
    with v.transaction() as db:
        r = v._read(db,key)
        sample(r)
        if r["source"] in INDEX.read_text().splitlines():
            raise ValueError("Nguồn nghiên cứu đã tách riêng, không học lại")
        for p, in db.execute("SELECT payload FROM cases WHERE expires>?",(time.time(),)):
            other = decode(p)
            if other.get("approved") and other["features"]==r["features"]:
                raise ValueError("Cửa sổ đã được duyệt")
        r.update(approved=time.time(),permission=True,quality=True)
        db.execute("UPDATE cases SET payload=? WHERE id=?",(encode(r),key))
    v.audit.record("case.approve",key)


def revoke(v,key):
    with v.transaction() as db:
        row = v._read(db,key)
        row.update(approved=None,permission=False,quality=False,revoked=time.time())
        db.execute("UPDATE cases SET payload=? WHERE id=?",(encode(row),key))
        v.clear_candidates()
    v.audit.record("case.revoke",key)


def approved_rows(records):
    rows = [r for r in records if r.get("approved") and r.get("permission") and r.get("quality")]
    identity = sorted(r["id"]+r["decision"]+str(r["approved"]) for r in rows)
    return hashlib.sha256("".join(identity).encode()).hexdigest()[:16],rows


def dataset(v):
    version,rows = approved_rows(v.rows())
    data = [sample(r) for r in rows]
    x = np.stack([f for f,_ in data]) if data else np.empty((0,7,48,17,2),np.float32)
    return version,x,np.asarray([y for _,y in data],dtype=np.int64)


def eligible(baseline,candidate,shadow_days,authorized):
    return (authorized is True and shadow_days>=7 and
            candidate["recall"]>=baseline["recall"]-.01 and candidate["fp"]<=baseline["fp"])


def candidate(v):
    version,new,labels = dataset(v)
    if set(labels)!={0,1}:
        raise ValueError("Cần mẫu được duyệt thuộc cả hai lớp")
    torch.manual_seed(731)
    with np.load(CORPUS,allow_pickle=False) as ds:
        idx = ds["split"]=="train"
        anchor,targets = ds["x"][idx],ds["y"][idx]
    # At least 3 anchor examples per new window. Only tune the final layer.
    n = min(len(new),len(anchor)//3)
    take = np.random.default_rng(731).permutation(len(new))[:n]
    x = torch.from_numpy(np.concatenate((anchor,new[take]))).cuda()
    y = torch.from_numpy(np.concatenate((targets,labels[take]))).cuda()
    model = load_model()
    model.requires_grad_(False)
    model.head.requires_grad_(True).train()
    optim = torch.optim.AdamW(model.head.parameters(),lr=1e-4)
    for batch in torch.randperm(len(x)).split(16):
        optim.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(augment(x[batch])),y[batch])
        loss.backward()
        optim.step()
    stream = BytesIO()
    torch.save(model.head.state_dict(),stream)
    encrypted = protect(stream.getvalue())
    path = v.root / ("candidate-"+version+".sealed")
    # Serialize publication with revoke/purge across the CLI and the UI.
    with v.transaction() as db:
        records = db.execute("SELECT payload FROM cases WHERE expires>?",(time.time(),))
        current,_ = approved_rows(decode(p) for p, in records)
        if current!=version:
            raise ValueError("Tập phản hồi đã thay đổi")
        staging = path.with_suffix(".partial")
        try:
            staging.write_bytes(encrypted)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    print("Ứng viên cục bộ chưa triển khai",version,n)
    return path


if __name__ == "__main__":
    if sys.argv[1:]==["index"]:
        index_sources()
    elif sys.argv[1:]==["candidate"]:
        candidate(Vault())
    else:
        raise SystemExit("python -m src.temporal.feedback [index|candidate]")
