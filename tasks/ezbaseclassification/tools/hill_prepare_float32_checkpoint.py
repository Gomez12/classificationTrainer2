"""Materialize lossless Float32 weights for a file-backed CPU inference comparison."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, update_current


def convert(source, output, stop):
    from safetensors import safe_open
    import torch

    weights = sha256()
    layouts = {}
    offset = 0
    with safe_open(source, framework="pt", device="cpu") as model:
        for key in model.keys():
            item = model.get_slice(key)
            if item.get_dtype() != "BF16":
                raise ValueError("The registered conversion expects BFloat16 source weights")
            shape = item.get_shape()
            size = prod(shape) * 4
            layouts[key] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        header = json.dumps({"__metadata__": {"format": "pt"}, **layouts}, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        prefix = len(header).to_bytes(8, "little") + header
        with output.open("xb") as stream:
            stream.write(prefix)
            weights.update(prefix)
            for key, layout in layouts.items():
                if monotonic() >= stop:
                    raise TimeoutError("The checkpoint conversion reached its review bound")
                item = model.get_slice(key)
                shape = layout["shape"]
                if shape:
                    rows = max(1, (4 * 1024 * 1024) // (prod(shape[1:]) * 4))
                    segments = (item[start:start + rows] for start in range(0, shape[0], rows))
                else:
                    segments = (model.get_tensor(key),)
                for segment in segments:
                    data = memoryview(segment.to(dtype=torch.float32).numpy()).cast("B")
                    stream.write(data)
                    weights.update(data)
    with safe_open(output, framework="pt", device="cpu") as result:
        if set(result.keys()) != layouts.keys() or any(result.get_slice(key).get_shape() != layout["shape"]
                                                       for key, layout in layouts.items()):
            raise ValueError("The converted checkpoint has different weight geometry")
    return weights.hexdigest(), len(layouts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    original = progress["model"]
    source = ROOT / original["download_path"]
    weights = "model.safetensors"
    if digest(source / weights) != original["files"][weights]:
        raise ValueError("The original model file differs from the registered checkpoint")
    target = FOLDER / "float32-cpu-checkpoint"
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=FOLDER, prefix="materialize-") as directory:
        draft = Path(directory) / target.name
        draft.mkdir()
        checksum, count = convert(source / weights, draft / weights, stop)
        for name, fingerprint in original["files"].items():
            if name != weights:
                copyfile(source / name, draft / name)
                if digest(draft / name) != fingerprint:
                    raise ValueError("A model sidecar differs from the registered copy")
        draft.rename(target)
    reference = {**original, "download_path": target.relative_to(ROOT).as_posix(),
                 "files": {**original["files"], weights: checksum}}
    info = {"model": reference, "original_weights_sha256": original["files"][weights], "tensors": count,
            "bytes": (target / weights).stat().st_size, "dtype": "float32", "seconds": monotonic() - started}
    artifact = FOLDER / f"{config['id']}.json"
    write_json(artifact, info)
    update_current(phase=f"Materialized {count} Float32 tensors with the original values",
                   hill_metrics={"weight tensors": count, "weight bytes": info["bytes"]},
                   provenance={"path": artifact.relative_to(ROOT).as_posix(), "sha256": digest(artifact)}, device="cpu")


if __name__ == "__main__":
    main()
