"""Resumable CPU or CUDA training of the single-model baseline."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from .data import PreparedDataset, collate
from .model import PolygonModel
from .losses import training_loss
from .gradients import clip_grad_norm
from .evaluate import evaluate
from .device import resolve_device, move_batch, portable_state


def save(path, model, optimizer, progress):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            state=portable_state(model),
            optimizer=optimizer.state_dict(),
            progress=progress,
            initial_log_size=progress["initial_log_size"],
            rng=dict(
                python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None
            ),
        ),
        temporary,
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "last.pt").exists() and not args.resume:
        raise ValueError("Run exists; provide --resume or choose a new output directory")
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    print(f"Training device: {device}", flush=True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    train = PreparedDataset(args.features, "train")
    validation = PreparedDataset(args.features, "validation")
    if not len(train) or not len(validation):
        raise ValueError("Nonempty train and validation splits are required")
    digest = hashlib.sha256((args.features / "index.json").read_bytes()).hexdigest()
    initial = float(
        torch.cat(
            [collate([train[i]])["target_log_size"].reshape(-1) for i in range(len(train))]
        ).median()
    )
    model = PolygonModel(initial).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    progress = dict(
        epoch=0,
        order=[],
        cursor=0,
        step=0,
        epoch_loss=0.0,
        epoch_n=0,
        best=-1.0,
        no_improvement=0,
        history=[],
        initial_log_size=initial,
        index_sha256=digest,
        config=config,
    )
    if args.resume:
        saved = torch.load(args.resume, weights_only=False, map_location="cpu")
        if "progress" not in saved:
            raise ValueError("Resume requires a resumable last.pt checkpoint")
        progress = saved["progress"]
        if progress["index_sha256"] != digest or progress["config"] != config:
            raise ValueError("Resume requires the same feature index and training configuration")
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"])
        cuda_rng = saved["rng"].get("cuda")
        if device.type == "cuda" and cuda_rng:
            for index, state in enumerate(cuda_rng[:torch.cuda.device_count()]):
                torch.cuda.set_rng_state(state, index)
    stopping = [False]

    def stop(*_):
        stopping[0] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    last_save = time.monotonic()
    while progress["epoch"] < config["epochs"]:
        if not progress["order"]:
            progress.update(order=list(range(len(train))), cursor=0, epoch_loss=0.0, epoch_n=0)
            random.shuffle(progress["order"])
        model.train()
        while progress["cursor"] < len(train):
            if stopping[0] or (args.output / "STOP_REQUESTED").exists():
                save(args.output / "last.pt", model, optimizer, progress)
                print("Paused; checkpoint saved.", flush=True)
                return
            indices = progress["order"][
                progress["cursor"] : progress["cursor"] + config["batch_size"]
            ]
            batch = collate([train[i] for i in indices], augment=config["augment_reference_ids"])
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model(batch), batch)["total"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            clip_grad_norm(model.parameters(), config["gradient_clip"])
            optimizer.step()
            progress["step"] += 1
            progress["cursor"] += len(indices)
            progress["epoch_loss"] += float(loss.detach()) * len(indices)
            progress["epoch_n"] += len(indices)
            if time.monotonic() - last_save > 60:
                save(args.output / "last.pt", model, optimizer, progress)
                last_save = time.monotonic()
        score = evaluate(model, validation)
        progress["epoch"] += 1
        if score["overall"]["mean_iou"] > progress["best"]:
            progress["best"] = score["overall"]["mean_iou"]
            progress["no_improvement"] = 0
            temporary = args.output / "best.tmp"
            torch.save(
                dict(state=portable_state(model), initial_log_size=initial, epoch=progress["epoch"]),
                temporary,
            )
            temporary.replace(args.output / "best.pt")
            (args.output / "best_validation.json").write_text(json.dumps(score, indent=2))
        else:
            progress["no_improvement"] += 1
        progress["history"].append(
            dict(
                epoch=progress["epoch"],
                updates=progress["step"],
                loss=progress["epoch_loss"] / progress["epoch_n"],
                validation=score["overall"],
            )
        )
        progress["order"] = []
        (args.output / "history.json").write_text(json.dumps(progress["history"], indent=2))
        save(args.output / "last.pt", model, optimizer, progress)
        print(json.dumps(progress["history"][-1]), flush=True)
        if (
            config["patience"] > 0
            and progress["epoch"] >= config["minimum_epochs"]
            and progress["no_improvement"] >= config["patience"]
        ):
            break


if __name__ == "__main__":
    main()
