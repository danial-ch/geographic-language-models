"""Device selection and tensor transfer for CPU and CUDA execution."""

import torch


def resolve_device(value="auto"):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu, cuda, cuda:N, and auto")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this Python environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device does not exist")
    return device


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()}


def model_device(model):
    if hasattr(model, "parameters"):
        return next(model.parameters(), torch.empty(0)).device
    return torch.device("cpu")


def portable_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}
