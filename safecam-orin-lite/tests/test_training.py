import json
import unittest
import numpy as np
import torch


class TrainingTests(unittest.TestCase):
    def test_metrics(self):
        from src.temporal.train import metrics
        m = metrics(np.array([1,1,0,0]),np.array([.8,.4,.6,.1]))
        self.assertEqual(m["f1"],.5)
        self.assertEqual([m[k] for k in ("tp","tn","fp","fn")],[1]*4)

    def test_best_on_disk_reproduces_test(self):
        from src.temporal.train import load_model, evaluate, REPORT
        from src.temporal.dataset import CORPUS
        report = json.loads(REPORT.read_text())
        with np.load(CORPUS) as ds:
            at = ds["split"]=="test"
            x = torch.from_numpy(ds["x"][at]).cuda()
            m = evaluate(load_model(),x,ds["y"][at],ds["group"][at])
        from scripts.baseline import BASELINE
        from src.ingest.manifest import sha
        reference = json.loads(BASELINE.read_text())
        self.assertEqual(reference["corpus"],sha(CORPUS))
        self.assertEqual(reference["test"],m)
        self.assertEqual(report["val"]["scene"]["f1"],
                         max(e["val_f1"] for e in report["history"]))
