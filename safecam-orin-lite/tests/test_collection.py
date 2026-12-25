import unittest
from collections import Counter
from src.ingest.collect import active_root
from src.ingest.manifest import load


class CollectionTests(unittest.TestCase):
    def test_all_sources(self):
        rows=load(active_root())
        self.assertEqual(len(rows),120)
        import json
        from pathlib import Path
        frozen = [json.loads(s) for s in Path("configs/sources.v2.jsonl").read_text("utf8").splitlines()]
        for record in frozen:
            self.assertTrue(record.pop("reference"))
        self.assertEqual(rows,frozen)
        for y in (0,1):
            self.assertEqual(Counter(r["origin"] for r in rows if r["y"]==y),
                             {"train":51,"val":9})
        self.assertTrue(all(r["source"]=="RWF-2000" for r in rows if r["split"]!="train"))
        self.assertTrue(all(r["seconds"]>=3.2 for r in rows))
