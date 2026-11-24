"""Area-overlap and validity metrics; invalid predictions score zero."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from shapely.geometry import Polygon, shape, mapping
from shapely.geometry.polygon import orient
from .data import PreparedDataset, collate
from .model import load_model


def prediction_geometry(prediction, i, row):
    origin, scale = np.array(row["origin"]), row["scale"]
    outer = (prediction["outer_xy"][i].cpu().numpy() - 0.5) * scale + origin
    hole = (prediction["hole_xy"][i].cpu().numpy() - 0.5) * scale + origin
    present = prediction["hole_logit"][i].sigmoid().item() >= 0.5
    return orient(Polygon(outer, [hole] if present else None), sign=1.0)


def summarize(records):
    if not records:
        return {"n": 0}
    mean = lambda key: float(np.mean([r[key] for r in records]))
    p, r = mean("precision"), mean("recall")
    distances = [r["centroid_km"] for r in records if r["centroid_km"] is not None]
    return dict(
        n=len(records),
        mean_iou=mean("iou"),
        mean_dice=mean("dice"),
        mean_precision=p,
        mean_recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
        valid_rate=mean("valid"),
        valid_centroid_n=len(distances),
        median_centroid_km=float(np.median(distances)) if distances else None,
    )


@torch.no_grad()
def evaluate(model, dataset, batch_size=8):
    model.eval()
    records = []
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        pred = model.generate(collate(rows, targets=False))
        for i, row in enumerate(rows):
            if row.get("target_geometry") is None:
                raise ValueError("Evaluation requires target geometry")
            g, target = prediction_geometry(pred, i, row), shape(row["target_geometry"])
            valid = bool(not g.is_empty and g.is_valid and g.area > 0)
            inter = g.intersection(target).area if valid else 0.0
            distance = None
            if valid:
                dx = (
                    (g.centroid.x - target.centroid.x)
                    * 111.320
                    * math.cos(math.radians(target.centroid.y))
                )
                dy = (g.centroid.y - target.centroid.y) * 110.570
                distance = math.hypot(dx, dy)
            records.append(
                dict(
                    id=row["id"],
                    n_references=row["nrefs"],
                    target_has_hole=bool(target.interiors),
                    valid=valid,
                    iou=inter / g.union(target).area if valid else 0.0,
                    dice=2 * inter / (g.area + target.area) if valid else 0.0,
                    precision=inter / g.area if valid else 0.0,
                    recall=inter / target.area,
                    centroid_km=distance,
                    prediction=mapping(g),
                )
            )
    return dict(
        overall=summarize(records),
        valid_only=summarize([r for r in records if r["valid"]]),
        by_reference_count={
            str(n): summarize([r for r in records if r["n_references"] == n])
            for n in sorted({r["n_references"] for r in records})
        },
        by_target_hole={
            str(h): summarize([r for r in records if r["target_has_hole"] == h])
            for h in [False, True]
        },
        examples=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, _ = load_model(args.checkpoint)
    data = PreparedDataset(args.features, args.split)
    if not len(data):
        raise ValueError("Requested split is empty")
    result = evaluate(model, data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
