from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

from src.notify.store import Vault
from src.temporal.train import V2
from src.ingest.manifest import sha


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.vault = Vault(Path(self.tmp.name))

    def test_exact_counts_independence_and_preview(self):
        from src.temporal import trials
        before = sha(V2)
        progress = []
        records = trials.run(self.vault,1,2,3,False,progress.append,lambda:False)
        self.assertEqual([(r["run"],r["epoch"]) for r in progress],
                         [(i,k) for i in [1,2] for k in [1,2,3]])
        self.assertEqual(len(records),2)
        self.assertNotEqual(records[0]["seed"],records[1]["seed"])
        self.assertEqual(trials.list_trials(self.vault),records[::-1])
        for r in records:
            self.assertEqual(r["feedback"],0)
            self.assertEqual(r["parent"],before)
            self.assertEqual(r["total"],15)
            model = trials.load_trial(self.vault,r["id"])
            self.assertEqual(model.training,False)
            self.assertEqual(r["epoch"],min(
                (p for p in progress if p["run"]==r["run"]),key=lambda p:p["loss"])["epoch"])
        self.assertEqual(sha(V2),before)
        self.assertEqual(len(list(self.vault.root.glob("*.sealed"))),2)
        self.assertFalse(list(self.vault.root.glob("*.pt")))

    def test_cancel_does_not_publish_partial_trial(self):
        from src.temporal import trials
        updates = []
        records = trials.run(self.vault,0,4,5,False,updates.append,lambda:len(updates)>=2)
        self.assertEqual(len(updates),2)
        self.assertEqual(records,[])
        self.assertEqual(trials.list_trials(self.vault),[])

    def test_invalid_counts_or_unreviewed_data(self):
        from src.temporal import trials
        for runs,epochs in ((0,1),(101,1),(1,0),(1,1001),(-1,3),(True,1)):
            with self.assertRaises(ValueError):
                trials.run(self.vault,0,runs,epochs,False,print,lambda:False)
        with self.assertRaises(ValueError):
            trials.run(self.vault,0,1,3,True,print,lambda:False)
        with self.assertRaises(ValueError):
            trials.load_trial(self.vault,"../oops")
        self.assertEqual(trials.list_trials(self.vault),[])

    def approve_pair(self):
        from src.temporal.feedback import approve
        from test_review import event,images
        for i,decision in enumerate(("yes","no")):
            obs = event()
            obs.features[0] *= i
            key = self.vault.add(f"trial-{i}",obs,images())
            self.vault.decide(key,decision,"")
            approve(self.vault,key,True,True)
        return key

    def test_revoke_disables_preview_and_erases_feedback_candidate(self):
        from src.temporal import trials
        from src.temporal.feedback import revoke
        key = self.approve_pair()
        record, = trials.run(self.vault,1,1,2,True,lambda _:None,lambda:False)
        self.assertEqual(record["feedback"],2)
        self.assertEqual(len(list(self.vault.root.glob("candidate-*.sealed"))),1)
        self.assertIsInstance(trials.load_trial(self.vault,record["id"]),torch.nn.Module)
        revoke(self.vault,key)
        self.assertFalse(trials.list_trials(self.vault))
        with self.assertRaises(ValueError):
            trials.load_trial(self.vault,record["id"])

    def test_review_change_during_training_cannot_be_published(self):
        from src.temporal import trials
        from src.temporal.feedback import revoke
        key = self.approve_pair()
        with self.assertRaises(ValueError):
            trials.run(self.vault,1,1,1,True,lambda _:revoke(self.vault,key),lambda:False)
        self.assertFalse(trials.list_trials(self.vault))
        self.assertFalse(list(self.vault.root.glob("*.partial")))
