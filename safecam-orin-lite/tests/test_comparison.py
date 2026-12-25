import json
import unittest


class ComparisonTests(unittest.TestCase):
    def test_replay_uses_same_holdout_and_correct_weights(self):
        from scripts.compare_pc import REPORT,REPLAY,counts,WEIGHTS
        from src.temporal.train import V3
        from src.ingest.manifest import sha,load
        if not REPLAY.exists():
            return
        report = json.loads(REPLAY.read_text("utf8"))
        self.assertEqual(report["manifest"],json.loads(REPORT.read_text("utf8"))["manifest"])
        rows = report["observations"]
        self.assertEqual([(r["file"],r["y"]) for r in rows],
                         [(r["file"],r["y"]) for r in load() if r["split"]=="test"])
        weights = WEIGHTS | ({"local":V3} if V3.exists() else {})
        for name,path in weights.items():
            self.assertEqual(report["model_sha"][name],sha(path))
            self.assertEqual(counts(rows,name),report["queue"][name])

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
