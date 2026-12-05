"""Generate GeoJSON polygons from prepared input features without target labels."""

import argparse
import json
from pathlib import Path
import torch
from shapely.geometry import mapping
from .data import PreparedDataset, collate
from .model import load_model
from .evaluate import prediction_geometry
from .device import resolve_device, move_batch, model_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--split", default="predict", choices=["train", "validation", "test", "predict"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_model(args.checkpoint)
    model.to(resolve_device(args.device))
    dataset = PreparedDataset(args.features, args.split)
    if not len(dataset):
        raise ValueError("Requested split is empty")
    features = []
    for start in range(0, len(dataset), 8):
        rows = [dataset[i] for i in range(start, min(start + 8, len(dataset)))]
        pred = model.generate(move_batch(collate(rows, targets=False), model_device(model)))
        for i, row in enumerate(rows):
            geometry = prediction_geometry(pred, i, row)
            features.append(
                dict(
                    type="Feature",
                    properties=dict(id=row["id"], valid=bool(geometry.is_valid)),
                    geometry=mapping(geometry),
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(type="FeatureCollection", features=features)))


if __name__ == "__main__":
    main()
