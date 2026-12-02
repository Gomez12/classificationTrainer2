"""Score complete CPU pairs for frozen 200-path baseline boards."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

from peft import PeftModel

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import assess
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH, logits, verify_adapter
from teacher_wide_order_stability import pair, rotate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    deadline = datetime.fromisoformat(config["stop_at"])
    catalog = Catalog(ROOT / config["catalog"])
    checkpoint = config["reference"]
    verify_adapter(checkpoint)
    source = config["models"][0]
    model = SemanticModel(ROOT / source["download_path"], source, device="cpu")
    model.torch.set_num_threads(config["threads"])
    model.model = PeftModel.from_pretrained(model.model, ROOT / checkpoint["path"], adapter_name="reference")
    model.model.eval()
    token_ids = [model.tokenizer.encode(str(index), add_special_tokens=False) for index in range(WIDTH + 1)]
    if any(len(tokens) != 1 for tokens in token_ids) or len({tokens[0] for tokens in token_ids}) != WIDTH + 1:
        raise ValueError("The score law requires unique single-token numeric options")
    ids = [tokens[0] for tokens in token_ids]
    rows = read_json(ROOT / config["panel"])
    rearranged = rotate(rows, config["rotation_seed"])
    originals, alternatives = [], []
    timings = []
    output = ROOT / config["output"]
    for before, after in zip(rows, rearranged, strict=True):
        if datetime.now(timezone.utc) >= deadline:
            break
        timestamp = perf_counter()
        for board, recorded in ((before, originals), (after, alternatives)):
            with model.torch.inference_mode():
                head, prompt_tokens = logits(model, [board], catalog)
            view = {key: board[key] for key in ("id", "expected", "paths")}
            view["scores"] = {"reference": head[0, ids].tolist()}
            view["batch_prompt_tokens"] = prompt_tokens
            recorded.append(view)
        timings.append(perf_counter() - timestamp)
        elapsed = perf_counter() - started
        aligned = pair(originals, alternatives, "reference", 0.5)
        write_json(output, {"catalog": catalog.version, "width": WIDTH, "device": model.device,
            "threads": config["threads"], "precision": "float32", "adapters": {"reference": checkpoint},
            "panels": {"original": {"cases": originals}, "alternate": {"cases": alternatives}},
            "metrics": assess(aligned, "combined", (0., 0.5, 1.5)),
            "paired_cases": len(originals), "expected_cases": len(rows), "seconds": elapsed,
            "mean_pair_seconds": fmean(timings), "paired_cases_per_minute": len(originals) * 60 / elapsed})
        print(f"Scored {before['id']} on CPU in {timings[-1]:.1f}s for both orders", flush=True)
    if not originals:
        raise TimeoutError("No complete CPU score pair finished")


if __name__ == "__main__":
    main()
