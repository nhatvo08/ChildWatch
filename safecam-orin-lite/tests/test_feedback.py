from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from test_review import event,images


class FeedbackTests(unittest.TestCase):
    def test_explicit_review_dedup_revoke_and_expire(self):
        from src.temporal.feedback import approve,revoke,dataset
        from src.notify.store import Vault
        with TemporaryDirectory() as temp:
            v = Vault(Path(temp))
            key = v.add("local",event(),images())
            v.ack(key)
            with self.assertRaises(ValueError):
                approve(v,key,True,True)
            v.decide(key,"no","")
            for flags in ((False,True),(True,False)):
                with self.assertRaises(ValueError):
                    approve(v,key,*flags)
            approve(v,key,True,True)
            version,x,y = dataset(v)
            self.assertEqual(y.tolist(),[0])
            self.assertEqual(x.shape,(1,7,48,17,2))
            other = v.add("duplicate",event(),images())
            v.decide(other,"yes","")
            with self.assertRaises(ValueError):
                approve(v,other,True,True)
            revoke(v,key)
            self.assertNotEqual(dataset(v)[0],version)
            self.assertEqual(len(dataset(v)[2]),0)
            approve(v,other,True,True)
            self.assertEqual(dataset(v)[2].tolist(),[1])
            v.purge(v.read(other)["expires"]+1)
            self.assertEqual(len(dataset(v)[2]),0)

    def test_uncertain_and_missing_features(self):
        from src.temporal.feedback import approve
        from src.notify.store import Vault
        with TemporaryDirectory() as temp:
            v = Vault(Path(temp))
            for d in ("unsure","no"):
                obs = event()
                if d=="no":
                    obs.features = None
                key = v.add(d,obs,images())
                v.decide(key,d,"")
                with self.assertRaises(ValueError):
                    approve(v,key,True,True)

    def test_candidate_isolated_and_removed(self):
        from src.temporal.feedback import approve,candidate,revoke
        from src.notify.store import Vault
        from src.temporal.train import BEST
        with TemporaryDirectory() as tmp:
            v = Vault(Path(tmp))
            original = BEST.stat().st_mtime_ns
            for i,decision in enumerate(("yes","no")):
                a = event()
                a.features[0] *= i
                key = v.add(decision,a,images())
                v.decide(key,decision,"")
                approve(v,key,True,True)
            path = candidate(v)
            self.assertTrue(path.exists())
            self.assertEqual(original,BEST.stat().st_mtime_ns)
            revoke(v,key)
            self.assertFalse(path.exists())

    def test_gate(self):
        from src.temporal.feedback import eligible
        baseline = dict(recall=.92,fp=3)
        args = (baseline,baseline,7,True)
        self.assertTrue(eligible(*args))
        for test in [(baseline,dict(recall=.9,fp=2),7,True),
                     (baseline,dict(recall=.93,fp=4),7,True),
                     (baseline,baseline,6,True),(baseline,baseline,7,False)]:
            self.assertFalse(eligible(*test))
