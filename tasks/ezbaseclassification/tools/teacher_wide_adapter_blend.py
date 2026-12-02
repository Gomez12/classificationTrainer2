"""Interpolate compatible LoRA tensors along a shared numeric-adapter training path."""

import argparse
from pathlib import Path
from shutil import copyfile

from framework.methodology.state import ROOT, digest, read_json, write_json
from safetensors.torch import load_file, save_file
import torch


def verified_adapter(descriptor):
    folder = ROOT / descriptor["path"]
    for filename, checksum in descriptor["files"].items():
        if digest(folder / filename) != checksum:
            raise ValueError(f"Checkpoint changed: {folder / filename}")
    if not {"adapter_config.json", "adapter_model.safetensors"} <= descriptor["files"].keys():
        raise ValueError("Incomplete LoRA checkpoint")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    original, current = config["original"], config["current"]
    reference, trained = verified_adapter(original), verified_adapter(current)
    if (reference / "adapter_config.json").read_bytes() != (trained / "adapter_config.json").read_bytes():
        raise ValueError("The compatible adapters must share an identical configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is needed for this experimental adapter operation")
    initial = load_file(reference / "adapter_model.safetensors", device="cuda:0")
    final = load_file(trained / "adapter_model.safetensors", device="cuda:0")
    if initial.keys() != final.keys():
        raise ValueError("LoRA checkpoint parameter names differ")
    if any(initial[key].shape != final[key].shape or initial[key].dtype != final[key].dtype for key in initial):
        raise ValueError("LoRA tensor shapes or dtypes differ")

    output = ROOT / config["output"]
    results = {}
    for fraction in config["fractions"]:
        if not 0 < fraction < 1:
            raise ValueError("Checkpoint interpolation requires a fraction between zero and one")
        folder = output.with_name(f"{output.stem}-{fraction:.2f}")
        folder.mkdir(exist_ok=False)
        copyfile(reference / "adapter_config.json", folder / "adapter_config.json")
        tensors = {key: torch.lerp(initial[key].float(), final[key].float(), fraction).to(initial[key].dtype).cpu()
                   for key in initial}
        save_file(tensors, folder / "adapter_model.safetensors", metadata={"format": "pt"})
        results[str(fraction)] = {"fraction": fraction, "steps": current["steps"],
                                  "examples": current["examples"], "path": folder.relative_to(ROOT).as_posix(),
                                  "files": {path.name: digest(path) for path in sorted(folder.iterdir())}}
    write_json(output, {"width": config["width"], "original": original, "current": current,
                        "tensors": len(initial), "blends": results})


if __name__ == "__main__":
    main()
