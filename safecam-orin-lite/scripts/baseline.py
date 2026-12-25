"""Evaluate the preserved model on the new holdout without changing weights."""
from src.temporal.dataset import CORPUS
from src.temporal.train import load_model,evaluate,write_report
from src.ingest.manifest import sha
from src.ingest.rwf import ROOT
import numpy as np
import torch

BASELINE = ROOT/"baseline.json"


def measure():
    with np.load(CORPUS,allow_pickle=False) as ds:
        test = ds["split"]=="test"
        x = torch.from_numpy(ds["x"][test]).cuda()
        result = evaluate(load_model(),x,ds["y"][test],ds["group"][test])
    write_report(BASELINE,dict(test=result,corpus=sha(CORPUS)))
    print("AIRTLab model on RWF holdout",result)


if __name__=="__main__":
    measure()
