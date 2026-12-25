"""Train one offline candidate from three explicitly labelled videos.

Decode locally, normalize in memory and supervise whole videos. No automatic
labelling of individual frames or addition to the locked evaluation splits.
"""
import argparse
from itertools import islice
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ingest.audit import REPORT as AUDIT,validate_report
from src.ingest.manifest import load,sha
from src.ops.lab import DATA
from src.perception.pose import Pose,read_video
from src.perception.tracking import Tracker
from src.perception.dyad import Pairs,tensor
from src.temporal.dataset import CORPUS,digest
from src.temporal.feedback import INDEX,index_sources
from src.temporal.train import V2,V2_REPORT,V3,V3_REPORT,load_model,evaluate,write_report


def verify_inputs(keys,excluded):
    if len(keys)!=3 or len(set(keys))!=3 or set(keys)&excluded:
        raise ValueError("Cần đúng 3 video khác nhau, không trùng dữ liệu đã dùng")


def check_signatures(new,prior):
    if any((d^s).bit_count()<=3 and (p^t).bit_count()<=3
           for d,p in new for s,t in prior):
        raise ValueError("Khung gần trùng với một video khác. Cần kiểm tra nguồn.")


def normalize(path,pose):
    reader = cv2.VideoCapture(str(path))
    try:
        width,height,frames = (int(reader.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT))
        rate = reader.get(cv2.CAP_PROP_FPS)
        if min(width,height)<=0 or not 10<=rate<=120 or frames/rate<3.2:
            raise ValueError("Video ngắn hoặc tốc độ khung hình không phù hợp")
        signatures = []
        for i in range(frames):
            if not reader.grab():
                raise ValueError("Video mất khung")
            if i%max(1,round(rate*.5))==0:
                ok,image = reader.retrieve()
                if not ok:
                    raise ValueError("Không đọc được khung kiểm tra")
                if image.std()>5:
                    signatures.append(digest(image))
    finally:
        reader.release()
    if not signatures:
        raise ValueError("Thiếu hình ảnh để đối chiếu")
    tracker,pairs = Tracker(10),Pairs()
    stream = read_video(path,10,portrait_fit=True)
    candidates = []
    seen = 0
    while batch:=list(islice(stream,6)):
        boxes = pose.batch([im for _,im in batch])
        for (t,_),people in zip(batch,boxes,strict=True):
            seen += 1
            for d in pairs.step(t,tracker.update(t,people)):
                if len(d.history)<10 or d.distance>3:
                    continue
                x = tensor(d.history)
                if not np.isfinite(x).all() or (x[2]>=.25).mean(axis=(0,1)).min()<.2:
                    continue
                priority = min(d.impulse,8)+2/(d.distance+.4)+len(d.history)*.15
                candidates.append((priority,t,x))
    # Never assign the clip label to every person. Pool selected interactions.
    selected = []
    for _,t,x in sorted(candidates,key=lambda item:-item[0]):
        if all(abs(t-previous)>=.8-1e-6 for previous,_ in selected):
            selected.append((t,x))
        if len(selected)==6:
            break
    if not selected:
        raise ValueError("Không trích được tương tác đủ tin cậy, dừng huấn luyện")
    meta = dict(width=width,height=height,fps=rate,frames=frames,seconds=frames/rate,
                sampled=seen,windows=len(selected),label=1,split="train",review="human_video")
    return np.stack([x for _,x in selected]),meta,signatures


def video_loss(logits,sizes):
    """One positive target per video, averaged over its strongest two windows."""
    if len(sizes)!=3 or min(sizes)<=0 or sum(sizes)!=len(logits):
        raise ValueError("Thiếu cửa sổ của một video đã duyệt")
    odds = logits[:,1]-logits[:,0]
    pooled = torch.stack([part.topk(min(2,len(part))).values.mean()
                          for part in odds.split(sizes)])
    return F.softplus(-pooled).mean()


def fit(model,ds,clips,epochs=12):
    # Locked backbone and batch statistics, original training windows as anchors.
    model.eval().requires_grad_(False)
    model.head.requires_grad_(True)
    train,val = ds["split"]=="train",ds["split"]=="val"
    device = next(model.parameters()).device
    old = torch.from_numpy(ds["x"][train]).to(device)
    labels = torch.from_numpy(ds["y"][train]).long().to(device)
    new = torch.from_numpy(np.concatenate(clips)).to(device)
    sizes = list(map(len,clips))
    weights = labels.bincount().float().reciprocal()
    x = torch.from_numpy(ds["x"][val]).to(device)
    y,groups = ds["y"][val],ds["group"][val]
    optim = torch.optim.AdamW(model.head.parameters(),lr=0.0001,weight_decay=.01)
    history = []
    best = None
    for epoch in range(1,epochs+1):
        optim.zero_grad(set_to_none=True)
        anchor = F.cross_entropy(torch.cat([model(b) for b in old.split(16)]),labels,weight=weights)
        positive = video_loss(model(new),sizes)
        loss = .9*anchor+.1*positive
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            stats = evaluate(model,x,y,groups)["scene"]
            scores = torch.cat([model(b).softmax(1)[:,1] for b in x.split(16)]).cpu().numpy()
            losses = []
            for g in np.unique(groups):
                p = float(scores[groups==g].mean())
                losses.append(-np.log(max(1e-7,p if y[groups==g][0] else 1-p)))
            record = dict(epoch=epoch,loss=loss.item(),val_loss=float(np.mean(losses)),
                          val_f1=stats["f1"],balanced_accuracy=(stats["recall"]+1-stats["fpr"])/2)
        if best is None or record["val_loss"]<best[0]:
            best = (record["val_loss"],epoch,{k:v.clone() for k,v in model.head.state_dict().items()})
        history.append(record)
    model.head.load_state_dict(best[2])
    return dict(history=history,best_epoch=best[1],val=evaluate(model,x,y,groups),
                anchor_windows=len(old),extra_windows=len(new))


def train(paths):
    from scripts.compare_pc import playback,counts
    from src.temporal.train import BEST
    if V3.exists() or V3_REPORT.exists():
        raise FileExistsError("Bản V3 đã tồn tại. Dừng để bảo toàn lần huấn luyện trước.")
    rows = load()
    validate_report(rows)
    parent = json.loads(V2_REPORT.read_text("utf8"))
    manifest = sha(DATA/"manifest.csv")
    audit = json.loads(AUDIT.read_text("utf8"))
    corpus = json.loads(CORPUS.with_suffix(".json").read_text("utf8"))
    if (manifest!=audit["manifest"] or manifest!=corpus["manifest"]
            or parent["corpus"]!=sha(CORPUS) or parent["model"]!=sha(V2)):
        raise ValueError("Tập nền hoặc trọng số V2 không khớp báo cáo")
    keys = [sha(p) for p in paths]
    verify_inputs(keys,set(INDEX.read_text().splitlines())|{r["sha"] for r in rows})
    cv2.setNumThreads(1)
    torch.manual_seed(731)
    pose = Pose()
    prior = [signature for values in audit["hashes"].values() for signature in values]
    clips,metadata = [],[]
    for i,(path,key) in enumerate(zip(paths,keys),1):
        features,meta,signatures = normalize(path,pose)
        if sha(path)!=key:
            raise ValueError("Video thay đổi trong khi trích xuất")
        check_signatures(signatures,prior)
        prior.extend(signatures)
        print("Train clip",i,meta,flush=True)
        clips.append(features)
        metadata.append(dict(meta,sha=key))
    model = load_model(V2)
    report = dict(parent=parent["model"],corpus=parent["corpus"],manifest=manifest,
                  clips=metadata,release=False,locked=False,threshold=.5,seed=731,
                  source="V2 + 3 locally labelled videos",scope="offline research",
                  normalized_fps=10,shape=[7,48,17,2],window_sec=3.2)
    staging = V3.with_suffix(".training")
    try:
        with np.load(CORPUS,allow_pickle=False) as ds:
            report.update(fit(model,ds,clips))
            torch.save(model.state_dict(),staging)
            winner = load_model(staging)
            if torch.equal(winner.head[1].weight,load_model(V2).head[1].weight):
                raise ValueError("Trọng số chưa thay đổi")
            test = ds["split"]=="test"
            x = torch.from_numpy(ds["x"][test]).to(next(winner.parameters()).device)
            report["scores"] = evaluate(winner,x,ds["y"][test],ds["group"][test])
        print("Selected",report["best_epoch"],"scene",report["scores"]["scene"],flush=True)
        models = {"baseline":load_model(BEST),"candidate":winner}
        observations = []
        for row in rows:
            if row["split"]=="test":
                observations.append(playback(row,pose,models,portrait_fit=True))
                if len(observations)%6==0:
                    print("Playback",len(observations),flush=True)
        report.update(model=sha(staging),observations=observations,queue=counts(observations,"candidate"))
        print("Queue",report["queue"],flush=True)
        if sha(V2)!=report["parent"] or sha(CORPUS)!=report["corpus"] or sha(DATA/"manifest.csv")!=manifest:
            raise ValueError("Dữ liệu nền thay đổi trong lúc đo")
        write_report(V3_REPORT,report)
        staging.rename(V3)
        index_sources(keys)
    finally:
        staging.unlink(missing_ok=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--violence",type=Path,nargs=3,required=True,
                        help="Three videos explicitly labelled by a human for local training")
    train(parser.parse_args().violence)
