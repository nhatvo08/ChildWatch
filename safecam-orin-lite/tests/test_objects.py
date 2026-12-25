import json
import unittest


class ObjectSelectionTests(unittest.TestCase):
    def test_kept_clips_have_contact_and_distinct_sources(self):
        from src.ingest.objects import AUDIT
        audit = json.loads(AUDIT.read_text("utf8"))
        self.assertEqual(len(audit["examined"]),120)
        rows = audit["selected"]
        self.assertEqual(len(rows),10)
        self.assertEqual(len({r["group"] for r in rows}),10)
        for row in rows:
            self.assertTrue(set(row["tags"]) & {"club","stab"})
            self.assertTrue(set(row["tags"]) & {"fight","punch","slap","kick","push","choke"})
            self.assertNotIn("gunshot",row["tags"])
            self.assertGreaterEqual(row["quality"],.5)
