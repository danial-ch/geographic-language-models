"""Input-only geometry/text features and canonical target-ring sampling."""

import hashlib
import math
import re
import numpy as np
import torch
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from transformers import BertModel, BertTokenizerFast
from .model import geometry_encoder
from .device import resolve_device


def leaves(geometry):
    if hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from leaves(part)
    else:
        yield geometry


def ring_samples(polygon, n=32):
    coords = np.asarray(orient(polygon, sign=1.0).exterior.coords)[:-1, :2]
    start = np.lexsort((coords[:, 1], coords[:, 0]))[0]
    coords = np.roll(coords, -start, axis=0)
    coords = np.concatenate([coords, coords[:1]])
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    positions = np.arange(n) * cumulative[-1] / n
    return np.stack([np.interp(positions, cumulative, coords[:, i]) for i in (0, 1)], 1)


def shared_frame(references, text):
    bounds = np.array([g.bounds for g in references])
    lo, hi = bounds[:, :2].min(0), bounds[:, 2:].max(0)
    origin = (lo + hi) / 2
    scale = max(float((hi - lo).max()) * 8, 1e-6)
    distances = [
        float(n) * (1.609344 if unit.lower().startswith("mile") else 1.0)
        for n, unit in re.findall(
            r"\b(\d+(?:\.\d+)?)\s*(miles?|kilomet(?:er|re)s?|km)\b", text, re.I
        )
    ]
    if distances:
        scale = max(scale, 4 * max(distances) / (math.pi * 6371.0088 / 180.0))
    return origin, scale


def scale_features(origin, scale):
    km = math.pi * 6371.0088 / 180.0
    lat = math.radians(float(origin[1]))
    return torch.tensor(
        [
            math.log10(max(scale * km * math.cos(lat), 1e-8)),
            math.log10(max(scale * km, 1e-8)),
            math.sin(lat),
        ],
        dtype=torch.float32,
    )


def marked_text(text, labels, reverse=False):
    identities = list(range(1, len(labels) + 1))
    if reverse:
        identities.reverse()
    mapping = {label: "REFMARK_" + str(i) for label, i in zip(labels, identities)}
    pattern = (
        r"(?<!\w)("
        + "|".join(re.escape(x) for x in sorted(labels, key=len, reverse=True))
        + r")(?!\w)"
    )
    text = re.sub(pattern, lambda match: mapping[match[0]], text)
    return (
        "Reference objects: "
        + " and ".join(mapping[label] for label in labels)
        + ". Description: "
        + text,
        identities,
    )


def marker_ids(text, offsets):
    result = torch.zeros(len(offsets), dtype=torch.long)
    for match in re.finditer(r"\bREFMARK_(\d+)\b", text):
        for i, (lo, hi) in enumerate(offsets):
            if lo < hi and lo < match.end() and hi > match.start():
                result[i] = int(match[1])
    return result


def boundary_fourier(polygon, origin, scale, encoder):
    a = (
        np.asarray(orient(polygon, sign=1.0).exterior.coords, dtype=np.float64)[:-1, :2] - origin
    ) / scale + 0.5
    edge = np.roll(a, -1, axis=0) - a
    mid = a + edge / 2
    u = encoder.U.numpy().astype(np.float64).reshape(-1)
    v = encoder.V.numpy().astype(np.float64).reshape(-1)
    norm = u * u + v * v
    result = np.zeros(len(u), dtype=np.complex128)
    for start in range(0, len(a), 512):
        e, m = edge[start : start + 512], mid[start : start + 512]
        phase = m[:, 0, None] * u + m[:, 1, None] * v
        slope = e[:, 0, None] * u + e[:, 1, None] * v
        cross = u * e[:, 1, None] - v * e[:, 0, None]
        result += (cross * np.exp(-2j * np.pi * phase) * np.sinc(slope)).sum(0)
    mask = norm > 0
    result[mask] *= 1j / (2 * np.pi * norm[mask])
    result[~mask] = polygon.area / (scale * scale)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite Fourier features")
    return torch.tensor(result, dtype=torch.complex64)


def polygon_fourier(polygon, encoder):
    lo, hi = np.array(polygon.bounds[:2]), np.array(polygon.bounds[2:])
    origin, scale = (lo + hi) / 2, max(float((hi - lo).max()), 1e-6)
    coords = (np.asarray(orient(polygon, sign=1.0).exterior.coords)[:-1, :2] - origin) / scale + 0.5
    start = np.lexsort((coords[:, 1], coords[:, 0]))[0]
    coords = np.roll(coords, -start, axis=0).astype(np.float32)
    check = Polygon(coords).buffer(0)
    if check.geom_type != "Polygon" or check.is_empty or check.interiors:
        raise ValueError("Polygon degenerates at Fourier input precision")
    try:
        result = encoder.polygon_ft(torch.tensor(coords)).reshape(-1)
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite Fourier features")
        return result
    except (RuntimeError, ValueError) as error:
        if not any(
            s in str(error) for s in ["linalg.inv", "singular", "Non-finite Fourier features"]
        ):
            raise
        return boundary_fourier(polygon, origin, scale, encoder)


class FeatureEncoder:
    def __init__(self, bert="bert-base-uncased", local_only=False, device="cpu"):
        self.device = resolve_device(device)
        self.tokenizer = BertTokenizerFast.from_pretrained(bert, local_files_only=local_only)
        self.bert = BertModel.from_pretrained(bert, local_files_only=local_only).to(self.device).eval()
        self.bert.requires_grad_(False)
        self.fourier_encoder = geometry_encoder().ft_encoder
        self.fourier_cache = {}
        self.text_cache = {}

    @torch.no_grad()
    def encode(self, identity, text, labels, references, target=None):
        origin, scale = shared_frame(references, text)
        xy, types, refids, components, positions = [], [], [], [], []
        fourier, ftrefs, areas = [], [], []
        for refid, reference in enumerate(references, 1):
            component = 0
            for g in leaves(reference):
                if g.geom_type == "Point":
                    parts = [(1, np.asarray(g.coords)[:, :2])]
                elif g.geom_type in ["LineString", "LinearRing"]:
                    parts = [
                        (
                            2,
                            np.array(
                                [
                                    [g.interpolate(d).x, g.interpolate(d).y]
                                    for d in np.linspace(0, g.length, 64)
                                ]
                            ),
                        )
                    ]
                elif g.geom_type == "Polygon":
                    parts = [(3, ring_samples(g, 64))] + [
                        (4, ring_samples(Polygon(h), 64)) for h in g.interiors
                    ]
                    exterior = Polygon(g.exterior)
                    key = hashlib.sha256(exterior.wkb).hexdigest()
                    if key not in self.fourier_cache:
                        if len(self.fourier_cache) >= 512:
                            self.fourier_cache.clear()
                        self.fourier_cache[key] = polygon_fourier(exterior, self.fourier_encoder)
                    fourier.append(self.fourier_cache[key])
                    ftrefs.append(refid)
                    areas.append(g.area)
                else:
                    raise ValueError("Unsupported reference geometry: " + g.geom_type)
                for kind, points in parts:
                    component += 1
                    if component > 16:
                        raise ValueError("More than 16 components in a reference")
                    xy.extend((points - origin) / scale + 0.5)
                    types.extend([kind] * len(points))
                    refids.extend([refid] * len(points))
                    components.extend([component] * len(points))
                    positions.extend(range(len(points)))
        weights = np.array(areas)
        for refid in set(ftrefs):
            mask = np.array(ftrefs) == refid
            weights[mask] /= weights[mask].sum()
        variants = []
        for reverse in ([False, True] if len(references) > 1 else [False]):
            marked, identities = marked_text(text, labels, reverse)
            if marked in self.text_cache:
                hidden, text_ids = self.text_cache.pop(marked)
            else:
                tokens = self.tokenizer(marked, return_tensors="pt", return_offsets_mapping=True)
                offsets = tokens.pop("offset_mapping")[0].tolist()
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                hidden = self.bert(**tokens).last_hidden_state[0].cpu()
                text_ids = marker_ids(marked, offsets)
                if len(self.text_cache) >= 2048:
                    self.text_cache.pop(next(iter(self.text_cache)))
            self.text_cache[marked] = (hidden, text_ids)
            variants.append(
                dict(
                    text_hidden=hidden,
                    text_reference_ids=text_ids,
                    identities=identities,
                )
            )
        return dict(
            id=identity,
            text=text,
            labels=labels,
            nrefs=len(references),
            xy=torch.tensor(np.array(xy), dtype=torch.float32),
            types=torch.tensor(types),
            refids=torch.tensor(refids),
            components=torch.tensor(components),
            positions=torch.tensor(positions),
            fourier=torch.stack(fourier) if fourier else torch.zeros(0, 210, dtype=torch.complex64),
            ftrefs=torch.tensor(ftrefs, dtype=torch.long),
            ftweights=torch.tensor(weights, dtype=torch.float32),
            variants=variants,
            scale_features=scale_features(origin, scale),
            origin=origin.tolist(),
            scale=scale,
            reference_geometries=[g.__geo_interface__ for g in references],
            target_geometry=target.__geo_interface__ if target is not None else None,
        )
