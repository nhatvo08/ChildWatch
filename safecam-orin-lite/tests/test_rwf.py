import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class SourceTests(unittest.TestCase):
    def test_original_key_and_checksum(self):
        from src.ingest.rwf import entry,verify
        payload = b"original"
        row = {"path":"data/RWF-2000 Sliced/train/NonFight/abc_12_3.avi",
               "size":8,"lfs":{"oid":hashlib.sha256(payload).hexdigest()}}
        info = entry(row)
        self.assertEqual(info["group"],"rwf/abc_12")
        self.assertEqual(info["y"],0)
        verify(info,payload)
        with self.assertRaises(ValueError):
            verify(info,b"replaced")
        with self.assertRaises(ValueError):
            entry(row | {"path":"../train/Fight/123.avi"})

    def test_catalog(self):
        from src.ingest.rwf import read_catalog
        rows = read_catalog()
        self.assertEqual(len(rows),2000)
        self.assertEqual(sum(r["y"] for r in rows),1000)
        self.assertTrue(all(len(r["sha"]) in (40,64) for r in rows))
