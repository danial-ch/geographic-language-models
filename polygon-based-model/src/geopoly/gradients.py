"""Gradient clipping with overflow-safe norm accumulation."""

import warnings
import torch


@torch.no_grad()
def clip_grad_norm(parameters, max_norm):
    parameters = list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(
            parameters, max_norm, error_if_nonfinite=True
        )
    except RuntimeError:
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients or not all(bool(g.isfinite().all()) for g in gradients):
            raise
        norms = torch.stack([g.double().norm() for g in gradients])
        total = norms.norm()
        if not bool(total.isfinite()):
            raise
        coefficient = (max_norm / (total + 1e-6)).clamp(max=1.0)
        for gradient in gradients:
            gradient.mul_(coefficient.to(gradient.dtype))
        warnings.warn("Gradient norm overflowed float32; clipped using float64.", RuntimeWarning)
        return total
