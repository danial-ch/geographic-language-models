"""Prepare JSONL examples into a feature cache."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shapely
from shapely.geometry import shape, Polygon
from .features import FeatureEncoder, shared_frame, marked_text, leaves, ring_samples
import torch


def geometry_hash(g):
    return hashlib.sha256(shapely.normalize(g).wkb).hexdigest()


def load_geometry(record):
    references = [shape(r["geometry"]) for r in record["references"]]
    target = shape(record["target"]) if record.get("target") else None
    return references, target


def validate(record, refs, target, config, tokenizer, inference=False):
    text = record.get("description", record.get("text", ""))
    labels = [str(r["id"]) for r in record["references"]]
    if (
        not 1 <= len(refs) <= config["max_references"]
        or len(set(labels)) != len(labels)
        or len(labels) != len(refs)
    ):
        raise ValueError("reference_count_or_labels")
    if not text or "TARGET" not in text:
        raise ValueError("missing_target_placeholder")
    if any(g.is_empty or not g.is_valid for g in refs):
        raise ValueError("invalid_reference_geometry")
    if any(
        g.geom_type not in ["Point", "LineString", "LinearRing", "Polygon"]
        for r in refs
        for g in leaves(r)
    ):
        raise ValueError("unsupported_reference_type")
    parts = sum(
        1 + len(g.interiors) if g.geom_type == "Polygon" else 1 for ref in refs for g in leaves(ref)
    )
    if parts > config["max_parts"]:
        raise ValueError("input_component_limit")
    marked, _ = marked_text(text, labels)
    if len(tokenizer(marked)["input_ids"]) > config["max_text_tokens"]:
        raise ValueError("text_token_limit")
    if not inference:
        if (
            target is None
            or target.geom_type != "Polygon"
            or target.is_empty
            or not target.is_valid
            or len(target.interiors) > 1
        ):
            raise ValueError("unsupported_target")
        if not config.get("allow_target_equals_reference", False) and any(
            geometry_hash(target) == geometry_hash(g) for g in refs
        ):
            raise ValueError("target_equals_reference")
        origin, scale = shared_frame(refs, text)
        coords = (shapely.get_coordinates(target) - origin) / scale + 0.5
        if coords.min() < 0.001 or coords.max() > 0.999:
            raise ValueError("target_outside_frame")
        if float((coords.max(0) - coords.min(0)).max()) < config["minimum_target_span"]:
            raise ValueError("target_below_resolution")
        if config.get("check_target_representation", True):
            approx = Polygon(
                ring_samples(target), [ring_samples(Polygon(h)) for h in target.interiors]
            )
            if (
                not approx.is_valid
                or approx.area <= 0
                or approx.intersection(target).area / approx.union(target).area
                < config["minimum_target_representation_iou"]
            ):
                raise ValueError("target_vertex_representation")
    return text, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bert", default="bert-base-uncased")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--device", default="auto", help="Device for frozen BERT; geometry processing stays on CPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--split-file", type=Path, help="Mapping of train/validation/test to IDs or records"
    )
    parser.add_argument(
        "--inference", action="store_true", help="Do not require or filter on a target geometry"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if (args.output / "index.json").exists():
        raise ValueError("Output already has an index; use a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "features").mkdir(exist_ok=True)
    raw = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if len({r["id"] for r in raw}) != len(raw):
        raise ValueError("Duplicate example IDs")
    requested = {}
    if args.split_file:
        for split, entries in json.loads(args.split_file.read_text()).items():
            if split not in ["train", "validation", "test", "predict"]:
                raise ValueError("Unsupported split: " + split)
            for entry in entries:
                identity = entry if isinstance(entry, str) else entry["id"]
                if identity in requested:
                    raise ValueError("An ID occurs in multiple requested splits")
                requested[identity] = split
    missing = set(requested) - {r["id"] for r in raw}
    if missing:
        raise ValueError("Requested split IDs missing from input")
    # Protect official-test target identities before selecting any training examples.
    test_hashes = {
        geometry_hash(shape(r["target"]))
        for r in raw
        if r.get("source") == "test" and r.get("target")
    }
    test_titles = {
        r.get("target_wikipedia")
        for r in raw
        if r.get("source") == "test" and r.get("target_wikipedia")
    }
    torch.set_num_threads(args.threads)
    encoder = FeatureEncoder(args.bert, args.local_only, device=args.device)
    candidates, excluded = [], Counter()
    for r in raw:
        if requested and r["id"] not in requested:
            continue
        try:
            if r.get("source") != "test" and (
                (r.get("target") and geometry_hash(shape(r["target"])) in test_hashes)
                or r.get("target_wikipedia") in test_titles
            ):
                raise ValueError("official_test_identity_overlap")
            refs, target = load_geometry(r)
            text, labels = validate(r, refs, target, config, encoder.tokenizer, args.inference)
            candidates.append((r, refs, target, text, labels))
        except (ValueError, KeyError) as error:
            if r["id"] in requested:
                raise ValueError(
                    f"Requested example {r['id']} failed preparation: {error}"
                ) from error
            excluded[str(error)] += 1
    random.Random(config["seed"]).shuffle(candidates)
    splits = {name: [] for name in ["train", "validation", "test", "predict"]}
    seen_target, seen_refs, seen_titles = set(), set(), set()
    pending = []
    requested_groups = {}
    for r, refs, target, text, labels in candidates:
        th = geometry_hash(target) if target is not None else None
        rh = tuple(sorted(geometry_hash(g) for g in refs))
        title = r.get("target_wikipedia")
        if not args.inference and (
            th in seen_target or rh in seen_refs or (title and title in seen_titles)
        ):
            if not requested:
                excluded["duplicate_target_or_reference_set"] += 1
                continue
        if requested:
            # Explicit grouped splits may retain repeated geometry within one split.
            keys = [("target", th), ("references", rh)]
            if title:
                keys.append(("title", title))
            for key in keys:
                previous = requested_groups.setdefault(key, requested[r["id"]])
                if previous != requested[r["id"]]:
                    raise ValueError("Requested splits share a target, reference set, or target title")
        seen_target.add(th)
        seen_refs.add(rh)
        if title:
            seen_titles.add(title)
        split = requested.get(
            r["id"],
            "predict" if args.inference else ("test" if r.get("source") == "test" else "pending"),
        )
        if r.get("source") == "test" and split in ["train", "validation"]:
            raise ValueError("Official-test observation assigned to training/development")
        pending.append((split, r, refs, target, text, labels))
    # Stratify the non-test pool by reference count; an explicit split file takes precedence.
    assignment = {}
    for count in sorted({len(x[2]) for x in pending if x[0] == "pending"}):
        members = [x[1]["id"] for x in pending if x[0] == "pending" and len(x[2]) == count]
        nval = round(len(members) * config["validation_fraction"])
        for i, identity in enumerate(members):
            assignment[identity] = "validation" if i < nval else "train"
    for i, (split, r, refs, target, text, labels) in enumerate(pending, 1):
        split = assignment[r["id"]] if split == "pending" else split
        row = encoder.encode(r["id"], text, labels, refs, target)
        row.update(source=r.get("source", "unknown"), operator=r.get("operator", "unknown"))
        name = "features/" + hashlib.sha256(str(r["id"]).encode()).hexdigest() + ".pt"
        torch.save(row, args.output / name)
        splits[split].append({"id": r["id"], "file": name})
        if i % 25 == 0:
            print(f"Prepared {i}/{len(pending)}", flush=True)
    index = dict(
        version=1,
        splits=splits,
        config=config,
        bert=args.bert,
        counts={k: len(v) for k, v in splits.items()},
        exclusions=dict(excluded),
        split_policy="Explicit split manifest or reference-count-stratified train/development; official-test source retained as test. Target/reference-set/title deduplication. Individual reference sharing permitted.",
    )
    (args.output / "index.json").write_text(json.dumps(index, indent=2))
    print(json.dumps(index["counts"]))


if __name__ == "__main__":
    main()
