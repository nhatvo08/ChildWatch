import unittest
from collections import Counter
from src.ingest.rwf import read_catalog
from src.ingest.collect import active_root
from src.ingest.manifest import load


class MigrationTests(unittest.TestCase):
    def test_no_aliases(self):
        pool = read_catalog()
        counts = Counter(r["sha"] for r in pool)
        ambiguous = {r["group"] for r in pool if counts[r["sha"]]>1}
        self.assertFalse(ambiguous & {r["group"] for r in load(active_root())})

    def test_excluded_and_isolated(self):
        from src.temporal.feedback import INDEX
        from src.ops.lab import DATA
        from src.ingest.audit import validate_report
        items = load(DATA)
        validate_report(items)
        excluded = set(INDEX.read_text().splitlines())
        self.assertTrue({r["sha"] for r in items} <= excluded)
        self.assertGreaterEqual(len(excluded),462)
        self.assertEqual({p.name for p in DATA.iterdir()},{"manifest.csv","bao_luc","khong_bao_luc"})
