"""Prepared-feature access and reference-aware padding."""

from functools import lru_cache
from pathlib import Path
import json
import random
import numpy as np
import torch
from shapely.geometry import shape, Polygon
from .features import ring_samples


class PreparedDataset:
    def __init__(self, directory, split):
        self.directory = Path(directory)
        self.index = json.loads((self.directory / "index.json").read_text())
        self.entries = self.index["splits"].get(split, [])

    def __len__(self):
        return len(self.entries)

    @lru_cache(maxsize=128)
    def __getitem__(self, index):
        return torch.load(
            self.directory / self.entries[index]["file"], weights_only=False, map_location="cpu"
        )


def collate(rows, augment=False, targets=True):
    bs = len(rows)
    ng = max(len(r["xy"]) for r in rows)
    nf = max(1, max(len(r["fourier"]) for r in rows))
    variants = [r["variants"][random.randrange(len(r["variants"])) if augment else 0] for r in rows]
    nt = max(len(v["text_hidden"]) for v in variants)
    nr = max(r["nrefs"] for r in rows)
    b = dict(
        xy=torch.zeros(bs, ng, 2),
        types=torch.zeros(bs, ng, dtype=torch.long),
        refids=torch.zeros(bs, ng, dtype=torch.long),
        components=torch.zeros(bs, ng, dtype=torch.long),
        positions=torch.zeros(bs, ng, dtype=torch.long),
        geometry_padding=torch.ones(bs, ng, dtype=torch.bool),
        fourier=torch.zeros(bs, nf, 210, dtype=torch.complex64),
        ftrefs=torch.zeros(bs, nf, dtype=torch.long),
        ftweights=torch.zeros(bs, nf),
        text_hidden=torch.zeros(bs, nt, 768),
        textids=torch.zeros(bs, nt, dtype=torch.long),
        text_padding=torch.ones(bs, nt, dtype=torch.bool),
        ref_padding=torch.ones(bs, nr, dtype=torch.bool),
        scale_features=torch.stack([r["scale_features"] for r in rows]),
        reference_centers=torch.zeros(bs, nr, 2, dtype=torch.float64),
    )
    for i, (r, v) in enumerate(zip(rows, variants)):
        n, f, t = len(r["xy"]), len(r["fourier"]), len(v["text_hidden"])
        mapping = torch.tensor([0] + v["identities"])
        for key in ["xy", "types", "components", "positions"]:
            b[key][i, :n] = r[key]
        b["refids"][i, :n] = mapping[r["refids"]]
        b["geometry_padding"][i, :n] = False
        b["fourier"][i, :f] = r["fourier"]
        b["ftrefs"][i, :f] = mapping[r["ftrefs"]]
        b["ftweights"][i, :f] = r["ftweights"]
        b["text_hidden"][i, :t] = v["text_hidden"]
        b["textids"][i, :t] = v["text_reference_ids"]
        b["text_padding"][i, :t] = False
        b["ref_padding"][i, : r["nrefs"]] = False
        for geometry, identity in zip(r["reference_geometries"], v["identities"]):
            g = shape(geometry)
            center = (np.array(g.bounds[:2]) + np.array(g.bounds[2:])) / 2
            b["reference_centers"][i, identity - 1] = torch.tensor(
                (center - r["origin"]) / r["scale"] + 0.5
            )
    if targets:
        outer, holes, presence = [], [], []
        for r in rows:
            if r.get("target_geometry") is None:
                raise ValueError("Training/evaluation requires target geometries")
            target = shape(r["target_geometry"])
            outer.append(
                torch.tensor(
                    (ring_samples(target) - np.array(r["origin"])) / r["scale"] + 0.5,
                    dtype=torch.float64,
                )
            )
            holes.append(
                torch.tensor(
                    (ring_samples(Polygon(target.interiors[0])) - np.array(r["origin"]))
                    / r["scale"]
                    + 0.5,
                    dtype=torch.float64,
                )
                if target.interiors
                else torch.zeros(32, 2, dtype=torch.float64)
            )
            presence.append(bool(target.interiors))
        b.update(
            target_xy=torch.stack(outer),
            target_hole_xy=torch.stack(holes),
            has_hole=torch.tensor(presence, dtype=torch.float32),
        )
        lo, hi = b["target_xy"].amin(1), b["target_xy"].amax(1)
        span = (hi - lo).clamp_min(1e-12)
        center = (lo + hi) / 2
        b.update(
            target_center=center,
            target_log_size=span.log().float(),
            target_local_outer=((b["target_xy"] - center[:, None]) / span[:, None]).float(),
            target_local_hole=((b["target_hole_xy"] - center[:, None]) / span[:, None]).float(),
        )
    return b
