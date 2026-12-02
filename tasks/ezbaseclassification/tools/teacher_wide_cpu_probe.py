"""Measure CPU fallback throughput for the unchanged 200-candidate numeric prompt."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from peft import PeftModel

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH, decision, logits, verify_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("The CPU probe requires 200 options")
    begun = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    base = config["models"][0]
    reference = config["reference"]
    verify_adapter(reference)
    model = SemanticModel(ROOT / base["download_path"], base, device="cpu")
    model.torch.set_num_threads(config["threads"])
    model.model = PeftModel.from_pretrained(model.model, ROOT / reference["path"], adapter_name="reference")
    model.model.eval()
    choice_ids = [model.tokenizer.encode(str(index), add_special_tokens=False) for index in range(WIDTH + 1)]
    if any(len(item) != 1 for item in choice_ids) or len({item[0] for item in choice_ids}) != WIDTH + 1:
        raise ValueError("Numeric tokens changed")
    choice_ids = [item[0] for item in choice_ids]
    source = read_json(ROOT / config["panel"])
    stream = ROOT / config["output"]
    rows = []
    stop = datetime.fromisoformat(config["stop_at"])
    for position in config["positions"]:
        if datetime.now(timezone.utc) >= stop:
            break
        case = source[position]
        started = perf_counter()
        with model.torch.inference_mode():
            full, length = logits(model, [case], catalog)
        result = decision(full[0, choice_ids].tolist(), case["paths"], config["margin"])
        rows.append({"id": case["id"], "expected": case["expected"], "prediction": result["path"],
                     "options": len(case["paths"]), "prompt_tokens": length,
                     "scoring_seconds": perf_counter() - started})
        write_json(stream, {"width": WIDTH, "device": model.device, "threads": config["threads"],
                            "results": rows, "seconds": perf_counter() - begun,
                            "rows_per_minute": len(rows) * 60 / (perf_counter() - begun)})
        print(f"Scored {case['id']} in {rows[-1]['scoring_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
