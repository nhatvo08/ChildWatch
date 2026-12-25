import json
import unittest


class ComparisonTests(unittest.TestCase):
    def test_matched_evaluation(self):
        from scripts.compare_pc import REPORT,compare,counts
        report = json.loads(REPORT.read_text("utf8"))
        self.assertEqual(compare(),report["scores"])
        rows = report["observations"]
        self.assertEqual(len(rows),18)
        for key in ("baseline","candidate"):
            self.assertEqual(counts(rows,key),report["queue"][key])
            stats=report["scores"][key]["scene"]
            self.assertEqual(sum(stats[k] for k in ("tp","tn","fp","fn")),report["coverage"])
        self.assertEqual(sum(r["y"] for r in rows),9)
