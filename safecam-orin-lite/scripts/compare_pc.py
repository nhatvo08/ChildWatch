"""Paired holdout comparison, including scenes where no pair was extracted."""
import argparse
import json
import cv2
import numpy as np
import torch

from src.ops.lab import DATA
from src.ingest.manifest import load,sha
from src.ingest.rwf import ROOT
from src.perception.pose import Pose,read_video
from src.perception.pipeline import Pipeline
from src.perception.playback import Buffered,detect_batches
from src.temporal.dataset import CORPUS
from src.temporal.inference import Monitor,score
from src.temporal.train import BEST,V2,V3,V2_REPORT,load_model,evaluate,metrics,write_report

REPORT = ROOT/"comparison.json"
REPLAY = ROOT/"replay.json"
WEIGHTS = {"baseline":BEST,"candidate":V2}


def compare():
    info = json.loads(V2_REPORT.read_text())
    if sha(CORPUS)!=info["corpus"] or sha(V2)!=info["model"]:
        raise ValueError("Cần đo lại trên cùng phiên bản dữ liệu và trọng số")
    with np.load(CORPUS,allow_pickle=False) as ds:
        test = ds["split"]=="test"
        x = torch.from_numpy(ds["x"][test]).cuda()
        return {key:evaluate(load_model(path),x,ds["y"][test],ds["group"][test])
                for key,path in WEIGHTS.items()}


def counts(rows,name):
    return metrics(np.array([r["y"] for r in rows]),np.array([int(r[name]>0) for r in rows]))


def playback(row,pose,models,*,portrait_fit=True):
    # Identical detections, clocks and track histories for both models.
    core = Pipeline(12,predict=lambda x:score(x,models["baseline"]))
    others = {k:Monitor(lambda x,m=m:score(x,m)) for k,m in models.items() if k!="baseline"}
    events = {name:[] for name in models}
    pair_frames = 0
    stream = Buffered(detect_batches(read_video(DATA/row["file"],12,portrait_fit=portrait_fit),
                                     pose,activity=core.activity,state=core.zoom_state))
    try:
        for t,image,boxes in stream:
            _,dyads,results = core.step(t,boxes)
            pair_frames += bool(dyads)
            events["baseline"].extend(results)
            for name,other in others.items():
                events[name].extend(other.tick(t,dyads))
    finally:
        stream.close()
    events["baseline"].extend(core.monitor.finish())
    for name,other in others.items():
        events[name].extend(other.finish())
    # Count whether any review would be proposed, before dedup or a daily quota.
    return dict(file=row["file"],y=row["y"],pair_frames=pair_frames,
                **{k:sum(e.stage in ("RED_CONFIRMED","YELLOW_LOG") for e in values)
                   for k,values in events.items()})


def main(replay=False):
    rows = [row for row in load() if row["split"]=="test"]
    report = json.loads(CORPUS.with_suffix(".json").read_text("utf8"))
    if report["manifest"]!=sha(DATA/"manifest.csv"):
        raise ValueError("Danh mục thay đổi")
    scores = compare()
    print("Scene", {k:v["scene"] for k,v in scores.items()},flush=True)
    cv2.setNumThreads(1)
    pose = Pose()
    weights = WEIGHTS | ({"local":V3} if replay and V3.is_file() else {})
    models = {k:load_model(p) for k,p in weights.items()}
    observations = []
    for row in rows:
        item = playback(row,pose,models)
        observations.append(item)
        print(item,flush=True)
    queue = {name:counts(observations,name) for name in models}
    result = dict(scores=scores,queue=queue,observations=observations,
                  model_sha={name:sha(p) for name,p in weights.items()},
                  coverage=sum(report["coverage"][row["group"]]>0 for row in rows),
                  manifest=report["manifest"],classroom_clips=0,locked=False)
    write_report(REPLAY if replay else REPORT,result)
    print("Review queue",queue)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    main(parser.parse_args().replay)
