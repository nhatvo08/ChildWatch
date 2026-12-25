import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from src.ingest.manifest import write,load,assign,validate,filename


def fake():
    rows = []
    for i in range(120):
        y = int(i<60)
        rows.append(dict(file=filename(y,i%60+1,"mp4" if i<10 else "avi"),
            group=f"group/{i}", source="AIRTLab" if i<10 else "RWF-2000",y=y,
            sha=f"{i:064x}",origin="train",action="contact",seconds=5,
            start=0,end=5,review="source",scope="research"))
    return rows


class ManifestTests(unittest.TestCase):
    def test_two_folders_and_roundtrip(self):
        rows = assign(fake())
        validate(rows)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root,rows)
            self.assertEqual(load(root,check_files=False),rows)
        for y in (0,1):
            self.assertEqual([sum(r["split"]==s and r["y"]==y for r in rows)
                              for s in ("train","val","test")],[42,9,9])

    def test_unsafe_paths_duplicates_and_wrong_labels(self):
        for patch in (dict(file="../bad.avi"),dict(group="group/1"),dict(sha=f"{1:064x}"),
                      dict(y=0),dict(end=8),dict(scope="unrestricted"),dict(split="test")):
            rows = assign(fake())
            rows[0].update(patch)
            with self.assertRaises(ValueError):
                validate(rows)
