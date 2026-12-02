"""Measure abstention calibration on the fixed wide supplier development menus."""

import argparse
from contextlib import nullcontext
from itertools import product
import json
from time import monotonic

import torch

from runtime.infer import choose_scores, score_decisions
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, model_inputs, read_json, save_json, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rows = checked_rows(config["development"])
    checkpoint = config["challenger_adapter"]
    if checksum(f"{checkpoint}/adapter_model.safetensors") != config["challenger_sha256"]:
        raise ValueError("The trained challenger checkpoint changed")
    model = model_inputs(config)
    model.load_inference_adapter(checkpoint, "challenger")
    prompts = [(row["prompt"], len(row["options"])) for row in rows]
    started = monotonic()
    output = {}
    for name in ("incumbent", "challenger"):
        scope = model.use_adapter(name) if name == "challenger" else nullcontext()
        with scope:
            logits = torch.cat(list(score_decisions(model, prompts, batch_size=4)))
        for bias, prior in product(config["biases"], config["priors"]):
            arm = f"{name}:{bias:g}:{prior:g}"
            for row, (position, margin) in zip(rows, choose_scores(logits, bias, prior), strict=True):
                menu = row["options"]
                row.setdefault("menus", {})[arm] = menu
                row.setdefault("predictions", {})[arm] = (
                    menu[position] if position < len(menu) and margin >= config["class_margin"] else None
                )
            output[arm] = {"adapter": name, "unknown_bias": bias, "rank_prior": prior, **stats(rows, arm)}
    seconds = monotonic() - started
    result = {"cases": len(rows), "seconds": seconds, "paired_cases_per_minute": len(rows) * 60 / seconds,
              "metrics": output, "rows": rows}
    save_json(ARTIFACTS / f'{config["id"]}.json', result)
    print(json.dumps({key: {n: v[n] for n in ("exact", "abstained", "exact_after_64")}
                      for key, v in output.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
