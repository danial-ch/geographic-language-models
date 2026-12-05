import unittest
import torch
from geopoly.gradients import clip_grad_norm


class GradientClippingTests(unittest.TestCase):
    def test_matches_standard_clipping(self):
        x = torch.nn.Parameter(torch.zeros(2))
        y = torch.nn.Parameter(torch.zeros(2))
        x.grad = torch.tensor([3., 4.])
        y.grad = x.grad.clone()
        actual = clip_grad_norm([x], 1.)
        expected = torch.nn.utils.clip_grad_norm_([y], 1., error_if_nonfinite=True)
        self.assertTrue(torch.equal(x.grad, y.grad))
        self.assertEqual(actual, expected)

    def test_finite_large_gradients(self):
        x = torch.nn.Parameter(torch.zeros(2))
        x.grad = torch.tensor([1e20, -1e20])
        with self.assertWarns(RuntimeWarning):
            norm = clip_grad_norm([x], 1.)
        self.assertTrue(bool(norm.isfinite()))
        self.assertAlmostEqual(float(x.grad.double().norm()), 1., places=6)

    def test_rejects_nonfinite_gradients(self):
        for value in [float('nan'), float('inf')]:
            x = torch.nn.Parameter(torch.zeros(2))
            x.grad = torch.tensor([value, 1.])
            with self.assertRaises(RuntimeError):
                clip_grad_norm([x], 1.)
