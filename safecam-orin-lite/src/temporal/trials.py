"""User-started PC experiments. Train the classifier only and never replace a base model."""
import copy
import json
import re
import secrets
import time
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from src.ingest.manifest import sha,load
from src.notify.store import decode,encode
from src.ops.lab import DATA
from src.temporal.dataset import CORPUS
from src.temporal.feedback import INDEX,approved_rows,sample
from src.temporal.train import BEST,V2,V3,V2_REPORT,V3_REPORT,load_model

BASES = (BEST,V2,V3)


def trial_path(vault,key):
    if not re.fullmatch(r"(?:candidate-)?trial-[a-f0-9]{32}",key):
        raise ValueError("Mã lần chạy không hợp lệ")
    return vault.root/(key+".sealed")


def feedback_snapshot(db):
    now = time.time()
    records = db.execute("SELECT payload FROM cases WHERE expires>?",(now,))
    version,rows = approved_rows(decode(p) for p, in records)
    excluded = set(INDEX.read_text().splitlines())
    if any(row["source"] in excluded for row in rows):
        raise ValueError("Trùng nguồn nghiên cứu. Cần kiểm tra lại mẫu phản hồi.")
    return version,rows


def check_feedback(db,record):
    if record["feedback"]:
        current,_ = feedback_snapshot(db)
        if current!=record["version"] or time.time()>=record["expires"]:
            raise ValueError("Tập phản hồi đã thay đổi hoặc hết hạn. Cần chạy lại.")


def list_trials(vault):
    vault.purge()
    result = []
    for pattern in ("trial-*.sealed","candidate-trial-*.sealed"):
        for path in vault.root.glob(pattern):
            try:
                record = decode(path.read_bytes())["record"]
                if trial_path(vault,record["id"])!=path:
                    continue
                if record["feedback"]:
                    with vault.transaction() as db:
                        check_feedback(db,record)
                result.append(record)
            except (OSError,ValueError,KeyError,TypeError):
                continue
    return sorted(result,key=lambda r:r["when"],reverse=True)


def load_trial(vault,key):
    path = trial_path(vault,key)
    vault.purge()
    if not path.is_file():
        raise ValueError("Bản thử đã hết hạn hoặc bị thu hồi.")
    payload = decode(path.read_bytes())
    record = payload["record"]
    source = BASES[record["base"]]
    if (key!=record["id"] or sha(source)!=record["parent"]
            or sha(CORPUS)!=record["corpus"]):
        raise ValueError("Trọng số hoặc dữ liệu nền đã thay đổi.")
    model = load_model(source)
    model.head.load_state_dict({name:torch.tensor(value) for name,value in payload["head"].items()})
    with vault.transaction() as db:
        check_feedback(db,record)
    return model.eval()


def publish(vault,record,head,cancelled):
    data = encode(dict(record=record,head={k:v.cpu().tolist() for k,v in head.items()}))
    path = trial_path(vault,record["id"])
    pending = path.with_suffix(".partial")
    with vault.transaction() as db:
        check_feedback(db,record)
        if cancelled():
            return False
        try:
            pending.write_bytes(data)
            if cancelled():
                return False
            pending.rename(path)
        finally:
            pending.unlink(missing_ok=True)
    return True


def training_data(vault,include_feedback):
    # The fixed validation set is used for epoch selection only. No test
    # observations are evaluated, mixed into training, or used for selection.
    load()
    report = json.loads(CORPUS.with_suffix(".json").read_text("utf8"))
    if sha(DATA/"manifest.csv")!=report["manifest"]:
        raise ValueError("Danh mục đã thay đổi. Cần kiểm tra lại dữ liệu nền.")
    with np.load(CORPUS,allow_pickle=False) as ds:
        split = ds["split"]
        train,val = split=="train",split=="val"
        x,y = ds["x"],ds["y"]
        features,labels = x[train],y[train]
        validation,truth,groups = x[val],y[val],ds["group"][val]
    metadata = dict(feedback=0,version=None,expires=None,anchors=len(features))
    if include_feedback:
        with vault.transaction() as db:
            version,rows = feedback_snapshot(db)
        examples = [sample(r) for r in rows]
        if {label for _,label in examples}!={0,1}:
            raise ValueError("Cần mẫu đã duyệt của cả hai lớp để thêm phản hồi.")
        # At least three anchor windows per additional example.
        repeats = max(1,(3*len(rows)+len(features)-1)//len(features))
        features = np.concatenate([features]*repeats+[np.stack([x for x,_ in examples])])
        labels = np.concatenate([labels]*repeats+[np.array([y for _,y in examples])])
        metadata.update(feedback=len(rows),version=version,expires=min(r["expires"] for r in rows),
                        anchors=metadata["anchors"]*repeats)
    return features,labels,validation,truth,groups,metadata


def embeddings(model,points,cancelled):
    device = next(model.parameters()).device
    batches = []
    with torch.no_grad():
        for x in torch.from_numpy(points).split(16):
            if cancelled():
                return None
            batches.append(model(x.to(device)).cpu())
    return torch.cat(batches)


def validate(head,x,membership,labels):
    with torch.no_grad():
        scores = membership @ head(x).softmax(1)
        loss = F.nll_loss(scores.clamp_min(1e-7).log(),labels)
        correct = int(((scores[:,1]>=.5)==labels).sum())
        return float(loss),correct


def run(vault,base,runs,epochs,include_feedback,progress,cancelled):
    if (type(base)!=int or not 0<=base<len(BASES)
            or type(runs)!=int or not 1<=runs<=100
            or type(epochs)!=int or not 1<=epochs<=1000 or type(include_feedback)!=bool):
        raise ValueError("Chọn 1–100 lần chạy và 1–1.000 vòng mỗi lần.")
    if cancelled():
        return []
    source = BASES[base]
    parent,corpus = sha(source),sha(CORPUS)
    if base:
        info = json.loads((V2_REPORT if base==1 else V3_REPORT).read_text("utf8"))
        if info["model"]!=parent or info["corpus"]!=corpus:
            raise ValueError("Bản gốc và tập khung xương không khớp.")
    x,y,val,truth,groups,meta = training_data(vault,include_feedback)
    model = load_model(source)
    # Cache only frozen graph outputs during the job, then optimize the small
    # linear layer on CPU. Each run has a fresh optimizer and local RNG.
    original = model.head.cpu()
    model.head = torch.nn.Identity()
    features = embeddings(model,x,cancelled)
    validation = embeddings(model,val,cancelled)
    del model
    if cancelled() or features is None or validation is None:
        return []
    labels = torch.as_tensor(y,dtype=torch.long)
    weights = labels.bincount().float().reciprocal()
    masks = np.stack([groups==g for g in np.unique(groups)])
    membership = torch.from_numpy(masks).float()
    membership /= membership.sum(1,keepdim=True)
    expected = torch.tensor([int(truth[m][0]) for m in masks])
    results = []
    seed = secrets.randbelow(2**31)
    for number in range(1,runs+1):
        if cancelled():
            break
        generator = torch.Generator().manual_seed(seed+number)
        head = copy.deepcopy(original).eval().requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
        best = None
        for epoch in range(1,epochs+1):
            if cancelled():
                return results
            for batch in torch.randperm(len(labels),generator=generator).split(16):
                if cancelled():
                    return results
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(features[batch]),labels[batch],weight=weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            loss,correct = validate(head,validation,membership,expected)
            if not np.isfinite(loss):
                raise ValueError("Sai số không hữu hạn. Đã dừng lần chạy.")
            row = dict(run=number,epoch=epoch,runs=runs,epochs=epochs,
                       correct=correct,total=len(expected),loss=loss)
            if best is None or loss<best[0]["loss"]:
                best = (row.copy(),copy.deepcopy(head.state_dict()))
            progress(row)
        if cancelled():
            break
        if sha(source)!=parent or sha(CORPUS)!=corpus:
            raise ValueError("Dữ liệu hoặc mô hình đã thay đổi trong khi chạy.")
        key = ("candidate-" if include_feedback else "")+"trial-"+uuid4().hex
        record = dict(best[0],**meta,id=key,when=time.time(),base=base,seed=seed+number,
                      parent=parent,corpus=corpus,release=False)
        if not publish(vault,record,best[1],cancelled):
            break
        results.append(record)
    return results
