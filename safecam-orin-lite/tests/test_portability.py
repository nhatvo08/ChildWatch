import unittest
import torch
from test_tracking import person


class PortableTests(unittest.TestCase):
    def test_pc_and_orin_match(self):
        from src.ops.compatibility import check_contract
        self.assertEqual(check_contract()["top_k"],8)
        for field,bad in (("input_size",[384,672]),("top_k_pairs",9),("stride_sec",1)):
            with self.assertRaises(ValueError):
                check_contract(**{field:bad})

    def test_headless_pipeline_and_cpu_weights(self):
        from src.perception.pipeline import Pipeline
        from src.temporal.train import load_model
        from src.temporal.inference import score
        import numpy as np
        model = load_model(device="cpu")
        self.assertEqual(next(model.parameters()).device.type,"cpu")
        self.assertTrue(0<=score(np.zeros((7,48,17,2),np.float32),model)<=1)
        core = Pipeline(12,predict=lambda x:.1)
        tracked,pairs,events = core.step(0,[person(100),person(150)])
        self.assertEqual((len(tracked),len(pairs),len(events)),(2,1,0))
        self.assertFalse(core.monitor.finish())
