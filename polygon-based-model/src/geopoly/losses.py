"""Soft polygon masks and squared-denominator soft Dice for training only."""

import torch


def soft_polygon_mask(vertices, points, temperature):
    a = vertices[:, None, :, :]
    b = vertices.roll(-1, 1)[:, None, :, :]
    q = points[:, :, None, :]
    edge = b - a
    t = ((q - a) * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-12)
    closest = a + t.clamp(0, 1)[..., None] * edge
    distance = ((q - closest).square().sum(-1) + 1e-12).sqrt().amin(-1)
    # Exact ray-crossing membership supplies the sign. Distance remains
    # differentiable w.r.t. vertices; membership is piecewise constant.
    with torch.no_grad():
        x, y = q.unbind(-1)
        ax, ay = a.unbind(-1)
        bx, by = b.unbind(-1)
        dy = by - ay
        safe = torch.where(dy.abs() > 1e-12, dy, torch.ones_like(dy))
        crossings = ((ay > y) != (by > y)) & (x < ax + (y - ay) * (bx - ax) / safe)
        inside = crossings.sum(-1).remainder(2).bool()
    signed = torch.where(inside, distance, -distance)
    return torch.sigmoid(signed / temperature)


def optional_hole_dice(
    pred_outer, pred_hole, probability, target_outer, target_hole, has_hole, resolution=64
):
    with torch.no_grad():
        both = torch.cat([pred_outer.detach(), target_outer], 1)
        lo = both.amin(1)
        hi = both.amax(1)
        span = (hi - lo).clamp_min(1e-3)
        lo = lo - 0.1 * span
        span = 1.2 * span
        axis = (
            torch.arange(resolution, dtype=target_outer.dtype, device=target_outer.device) + 0.5
        ) / resolution
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        unit = torch.stack([xx.flatten(), yy.flatten()], -1)
        points = lo[:, None, :] + unit[None, :, :] * span[:, None, :]
        temperature = (span.amin(-1) / resolution * 0.75)[:, None]
        truth = soft_polygon_mask(target_outer, points, temperature) * (
            1 - has_hole[:, None] * soft_polygon_mask(target_hole, points, temperature)
        )
    prediction = soft_polygon_mask(pred_outer, points, temperature) * (
        1 - probability[:, None] * soft_polygon_mask(pred_hole, points, temperature)
    )
    return (
        1
        - (2 * (prediction * truth).sum(-1) + 1e-6)
        / (prediction.square().sum(-1) + truth.square().sum(-1) + 1e-6)
    ).mean()


def training_loss(prediction, batch):
    span = batch["target_log_size"].exp().double().clamp_min(1e-5)
    location = torch.log1p((prediction["center"] - batch["target_center"]).abs() / span).mean()
    size = torch.nn.functional.smooth_l1_loss(prediction["log_size"], batch["target_log_size"])
    outer = (prediction["local_outer"] - batch["target_local_outer"]).abs().mean((1, 2))
    hole = (prediction["local_hole"] - batch["target_local_hole"]).abs().mean((1, 2))
    local = ((outer + batch["has_hole"] * hole) / (1 + batch["has_hole"])).mean()
    dice = optional_hole_dice(
        prediction["local_outer"],
        prediction["local_hole"],
        prediction["hole_logit"].sigmoid(),
        batch["target_local_outer"],
        batch["target_local_hole"],
        batch["has_hole"],
        resolution=32,
    )
    presence = torch.nn.functional.binary_cross_entropy_with_logits(
        prediction["hole_logit"], batch["has_hole"]
    )
    return {
        "total": location + 0.25 * size + 0.5 * local + 0.05 * dice + 0.01 * presence,
        "location": location,
        "log_size": size,
        "local_shape": local,
        "dice": dice,
        "hole_bce": presence,
    }
