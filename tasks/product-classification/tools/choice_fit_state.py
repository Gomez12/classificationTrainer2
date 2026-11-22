"""Persist optimizer and random state for bounded, resumable choice training."""

from pathlib import Path
from tempfile import TemporaryDirectory


FIT_STATE = "training-state.pt"


def save_fit_state(torch, destination, optimizer, rng, device, recipe, training_index):
    device_rng = getattr(torch, device).get_rng_state() if device in {"mps", "cuda"} else None
    payload = {
        "version": 1,
        "recipe": recipe,
        "training_index": training_index,
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "device_rng": device_rng,
    }
    with TemporaryDirectory(dir=destination) as folder:
        ready = Path(folder) / FIT_STATE
        torch.save(payload, ready)
        ready.replace(destination / FIT_STATE)


def restore_fit_state(torch, source, optimizer, rng, device, recipe, training_index):
    payload = torch.load(source, weights_only=True, map_location="cpu")
    if (payload.get("version") != 1 or payload.get("recipe") != recipe
            or payload.get("training_index") != training_index):
        raise ValueError("The optimizer checkpoint belongs to a different training recipe or sample offset")
    optimizer.load_state_dict(payload["optimizer"])
    rng.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if device in {"mps", "cuda"}:
        getattr(torch, device).set_rng_state(payload["device_rng"])
