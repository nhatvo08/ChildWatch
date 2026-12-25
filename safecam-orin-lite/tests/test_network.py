import unittest
import torch


class GraphTests(unittest.TestCase):
    def test_symmetric_and_finite(self):
        from src.temporal.network import DyadGCNLite
        model = DyadGCNLite().cuda().eval()
        self.assertEqual(len(model.blocks),6)
        self.assertAlmostEqual(sum(p.numel() for p in model.parameters())/1e6,1.64,delta=.04)
        x = torch.randn(2,7,48,17,2,device="cuda")
        x[0].zero_()
        with torch.no_grad():
            y = model(x)
            self.assertEqual(tuple(y.shape),(2,2))
            torch.testing.assert_close(y,model(x.flip(-1)),atol=1e-5,rtol=1e-5)
            self.assertTrue(y.isfinite().all())

    def test_gradient_reaches_both_people(self):
        from src.temporal.network import DyadGCNLite
        model = DyadGCNLite().cuda()
        x = torch.randn(2,7,48,17,2,device="cuda",requires_grad=True)
        model(x).square().mean().backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertTrue((x.grad.abs().sum((0,1,2,3))>0).all())
