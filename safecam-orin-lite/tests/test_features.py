import json
import unittest
import numpy as np


class FeatureTests(unittest.TestCase):
    def test_windows_traceable_to_new_set(self):
        from src.ingest.manifest import load
        from src.temporal.dataset import CORPUS
        meta=json.loads(CORPUS.with_suffix(".json").read_text("utf8"))
        rows={r["group"]:r for r in load()}
        self.assertEqual(set(meta["coverage"]),set(rows))
        with np.load(CORPUS) as ds:
            self.assertEqual(len(ds["group"]),sum(meta["coverage"].values()))
            self.assertGreater(len(ds["group"]),60)
            for g,y,s,t,ids in zip(ds["group"],ds["y"],ds["split"],ds["time"],ds["pair"]):
                self.assertEqual((y,s),(rows[g]["y"],rows[g]["split"]))
                self.assertLessEqual(t,rows[g]["end"])
                self.assertEqual(len(set(ids)),2)
