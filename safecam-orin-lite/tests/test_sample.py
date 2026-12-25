import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.ingest import sample
from src.ingest.manifest import assign,sha,write
from test_manifest import fake


class SampleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        change = patch.object(sample,"DATA",self.root)
        change.start()
        self.addCleanup(change.stop)
        self.rows = assign(fake())
        self.test_files = []
        for row in self.rows:
            path = self.root/row["file"]
            if row["split"]=="test":
                self.test_files.append(path)
            elif path.name not in ("BL_001.mp4","KBL_001.avi"):
                continue
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(row["file"].encode())
            row["sha"] = sha(path)
        write(self.root,self.rows)

    def test_only_test_split_without_immediate_repeats(self):
        with patch.object(sample,"choice",side_effect=lambda paths:paths[0]) as pick:
            first = sample.choose_sample()
            self.assertEqual(set(pick.call_args.args[0]),set(self.test_files))
            second = sample.choose_sample(first)
            self.assertNotEqual(first,second)
            self.assertEqual(set(pick.call_args.args[0]),set(self.test_files)-{first})

    def test_missing_files_never_fall_back_to_training(self):
        for path in self.test_files[1:]:
            path.unlink()
        only = self.test_files[0]
        self.assertEqual(sample.choose_sample(only),only)
        only.unlink()
        with self.assertRaisesRegex(ValueError,"tập kiểm tra"):
            sample.choose_sample()

    def test_tampered_video_and_missing_manifest(self):
        path = self.test_files[0]
        path.write_bytes(b"changed")
        with patch.object(sample,"choice",return_value=path):
            with self.assertRaisesRegex(ValueError,"đã thay đổi"):
                sample.choose_sample()
        (self.root/"manifest.csv").unlink()
        with self.assertRaisesRegex(ValueError,"manifest.csv"):
            sample.choose_sample()

    def test_path_outside_datasets_rejected_before_opening(self):
        with patch.object(sample,"load",return_value=[dict(file="../other.avi",split="test")]):
            with self.assertRaisesRegex(ValueError,"Đường dẫn"):
                sample.choose_sample()
