"""Training is explicit and offline. Holdout scores are computed after selection."""
import json
import numpy as np
import torch
from torch import nn

from src.ops.lab import MODELS,RUN
from src.temporal.dataset import CORPUS
from src.ingest.manifest import sha,load
from src.ingest.rwf import ROOT
from src.temporal.network import DyadGCNLite

BEST = MODELS/"checkpoints/airtlab.pt"
REPORT = RUN/"metrics.json"
V2 = MODELS/"checkpoints/rwf-air-v2.pt"
V2_REPORT = ROOT/"fit.json"
V3 = MODELS/"checkpoints/rwf-air-local-v3.pt"
V3_REPORT = ROOT/"local-v3.json"


def selection(stats):
    return (stats["balanced_accuracy"],stats["val_f1"],-stats["epoch"])


def metrics(y,scores,threshold=.5):
    pred,pos = scores>=threshold,y==1
    tp,tn,fp,fn = [int(m.sum()) for m in (pred&pos,~pred&~pos,pred&~pos,~pred&pos)]
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),fpr=fp/max(1,tn+fp))


def augment(x):
    # Mirror image including anatomical left/right and signed vector channels.
    if torch.rand(()) < .5:
        x = x[:,:,:, [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15],:]
        x[:,[0,3,5]] *= -1
    if torch.rand(()) < .5:
        x = x.flip(4)
    return x * (torch.rand_like(x[:,2:3]) > .04)


def load_model(path=BEST,device=None):
    model = DyadGCNLite()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


@torch.inference_mode()
def evaluate(model,x,y,groups):
    model.eval()
    scores = torch.cat([model(b).softmax(1)[:,1] for b in x.split(16)]).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Điểm không hữu hạn")
    keys = np.unique(groups)
    true = np.array([y[groups==key][0] for key in keys])
    mean = np.array([scores[groups==key].mean() for key in keys])
    return dict(window=metrics(y,scores),scene=metrics(true,mean))


def write_report(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf8")
    tmp.replace(path)


def train(epochs=80,patience=15):
    load()
    torch.manual_seed(731)
    RUN.mkdir(exist_ok=True,parents=True)
    BEST.parent.mkdir(exist_ok=True,parents=True)
    with np.load(CORPUS,allow_pickle=False) as ds:
        x = torch.from_numpy(ds["x"]).cuda()
        y,g,split = ds["y"],ds["group"],ds["split"]
    train_idx = torch.from_numpy(np.flatnonzero(split=="train")).cuda()
    labels = torch.from_numpy(y).long().cuda()
    val = split=="val"
    validation = x[val],y[val],g[val]
    model = DyadGCNLite().cuda()
    loss_fn = nn.CrossEntropyLoss(weight=labels[train_idx].bincount().float().reciprocal())
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    history = []
    best,chosen = (-1.,-1.,0),0
    temp = V2.with_suffix(".training")
    for epoch in range(1,epochs+1):
        model.train()
        losses = []
        for idx in train_idx[torch.randperm(len(train_idx))].split(16):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(augment(x[idx])),labels[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        stats = evaluate(model,*validation)
        f1 = stats["scene"]["f1"]
        balanced = (stats["scene"]["recall"]+1-stats["scene"]["fpr"])/2
        history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),val_f1=f1,
                            balanced_accuracy=balanced))
        rank = selection(history[-1])
        if rank > best:
            selected = stats
            best,chosen = rank,epoch
            torch.save(model.state_dict(),temp)
        write_report(ROOT/"progress.json",history)
        if epoch==1 or epoch%5==0:
            print(history[-1],flush=True)
        if epoch-chosen >= patience:
            break
    winner = load_model(temp)
    if evaluate(winner,*validation)!=selected:
        raise ValueError("Khác kết quả khi nạp lại trọng số")
    report = dict(source="RWF-2000 + AIRTLab",seed=731,threshold=.5,locked=False,
                  parameters=sum(p.numel() for p in winner.parameters()),
                  best_epoch=chosen,history=history,val=selected,model=sha(temp),
                  corpus=sha(CORPUS),classroom_clips=0)
    temp.replace(V2)
    write_report(V2_REPORT,report)
    print("Best",chosen,"parameters",report["parameters"],"validation",selected)


if __name__ == "__main__":
    train()
