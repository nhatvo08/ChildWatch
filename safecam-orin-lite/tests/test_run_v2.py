import json
import unittest
import numpy as np
import torch


class TrainingV2Tests(unittest.TestCase):
    def test_held_out_and_independent_checkpoint(self):
        from src.temporal.train import V2,BEST,V2_REPORT,load_model,evaluate,selection
        from src.ingest.manifest import sha
        from src.temporal.dataset import CORPUS
        stats = json.loads(V2_REPORT.read_text())
        self.assertNotEqual(sha(BEST),sha(V2))
        self.assertEqual(sha(V2),stats["model"])
        self.assertEqual(sha(CORPUS),stats["corpus"])
        self.assertEqual(stats["best_epoch"],max(stats["history"],key=selection)["epoch"])
        with np.load(CORPUS) as ds:
            idx=ds["split"]=="val"
            x=torch.from_numpy(ds["x"][idx]).cuda()
            self.assertEqual(evaluate(load_model(V2),x,ds["y"][idx],ds["group"][idx]),stats["val"])
        self.assertNotIn("test",stats)
