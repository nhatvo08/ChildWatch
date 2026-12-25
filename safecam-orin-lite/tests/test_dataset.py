import unittest
import numpy as np


class DatasetTests(unittest.TestCase):
    def test_views_and_similar_candidates_together(self):
        from src.temporal.dataset import partition, digest
        sig = digest(np.zeros((384,672,3),np.uint8))
        ids = {f"{k}/{i}": [] for k in (0,1) for i in range(12)}
        ids["0/1"] = [sig]
        ids["0/4"] = [(1,1)]
        result = partition(ids)
        self.assertEqual(result["0/1"],result["0/4"])
        self.assertEqual(set(result.values()),{"train","val","test"})
        self.assertEqual(result,partition(ids))

    def test_batch_retains_people(self):
        from src.perception.pose import Pose,read_video
        from src.ingest.manifest import SAMPLE
        samples = read_video(SAMPLE,10)
        images = [next(samples)[1] for _ in range(4)]
        self.assertTrue(all(len(p)>=2 for p in Pose().batch(images)))

    def test_locked_blocks_actor_session_scene_and_near_duplicate(self):
        from src.temporal.locked import verify_locked
        rows = [dict(split=name,actors=[name],corridor=name,session=name,source=name,
                     signatures=[(255 << (i*8),255 << (i*8))],group="A",consent=True)
                for i,name in enumerate(("train","val","test"))]
        verify_locked(rows)
        for key in ("actors","session","corridor","source","signatures"):
            with self.assertRaises(ValueError):
                verify_locked([*rows[:2],rows[2] | {key:rows[0][key]}])
        with self.assertRaises(ValueError):
            verify_locked([*rows[:2],rows[2] | {"consent":False}])

    def test_materialized_corpus(self):
        from src.temporal.dataset import CORPUS
        import json
        from itertools import combinations
        report = json.loads(CORPUS.with_suffix(".json").read_text("utf8"))
        sig,groups = report["signatures"],report["split"]
        for a,b in combinations(sig,2):
            if groups[a] != groups[b]:
                self.assertFalse(any((d^s).bit_count()<=3 and (p^t).bit_count()<=3
                                     for d,p in sig[a] for s,t in sig[b]))
        with np.load(CORPUS,allow_pickle=False) as ds:
            self.assertEqual(ds["x"].shape[1:],(7,48,17,2))
            self.assertTrue(np.isfinite(ds["x"]).all())
            for group in set(ds["group"]):
                self.assertEqual(len(set(ds["split"][ds["group"] == group])),1)
            for split in ("train","val","test"):
                self.assertEqual(set(ds["y"][ds["split"] == split]),{0,1})
