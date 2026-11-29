"""Create a fingerprinted local precision variant from the verified F16 GGUF."""

import argparse
from pathlib import Path
import subprocess
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    source = ROOT / config["source_model"]
    quantizer = ROOT / config["quantizer"]
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=35)
    precision = config["precision"]
    output = FOLDER / f"{config['id']}-{precision}.gguf"
    intermediate = output.with_suffix(".partial.gguf")
    if output.exists() or intermediate.exists():
        raise FileExistsError("The experiment model identifier already exists")
    try:
        subprocess.run([quantizer, *config.get("quantizer_options", []), source, intermediate,
                        precision, str(config["threads"])],
                       check=True, cwd=ROOT, timeout=max(1, stop - monotonic()))
        with intermediate.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("The precision tool did not produce a GGUF model")
        size = intermediate.stat().st_size
        if not 1024 ** 2 < size < source.stat().st_size:
            raise ValueError("The precision artifact size is inconsistent with quantization")
        intermediate.replace(output)
    finally:
        intermediate.unlink(missing_ok=True)
    path = FOLDER / f"{config['id']}.json"
    descriptor = {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output),
                  "precision": precision, "bytes": size}
    write_json(path, {
        "model": descriptor, "source": {"path": config["source_model"],
                                       "sha256": config["inputs"][config["source_model"]]},
        "quantizer": {"path": config["quantizer"], "sha256": config["inputs"][config["quantizer"]]},
        "options": config.get("quantizer_options", []), "threads": config["threads"],
        "source_bytes": source.stat().st_size, "seconds": monotonic() - started,
    })
    update_current(phase=f"Built a verified {precision} model for local comparison",
                   hill_metrics={"quantized weight bytes": size},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
