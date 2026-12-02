"""Train a semantic selector for literal quantity spans and the correct packaging scope."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys
from time import monotonic

from catalog import TASK
from semantic import ABSTAIN, ASSETS, digest, read_tsv, setup
from semantic_attributes import selection

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from trade_fields import MEASUREMENT_NAMES, measurement_options


def scores(torch, tok, model, row):
    choices = measurement_options(row["evidence"])
    values = {code: value["label"] for code, value in choices.items()}
    candidates = [*values, ABSTAIN]
    if not values:
        return candidates, torch.zeros(1, device="cuda")
    logits = selection(torch, tok, model, row["evidence"], "The individual listed trade item",
                       MEASUREMENT_NAMES[row["field"]], values)
    return candidates, logits


def evaluate(torch, tok, model, rows):
    started = monotonic()
    model.eval()
    counts = Counter(correct=0, emitted=0, supported=0, expected=0, false_fill=0)
    predictions = []
    with torch.inference_mode():
        for row in rows:
            candidates, logits = scores(torch, tok, model, row)
            gold = row["value"]
            prediction = candidates[int(logits.argmax())]
            counts["correct"] += prediction == gold
            counts["emitted"] += prediction != ABSTAIN
            counts["expected"] += gold != ABSTAIN
            counts["supported"] += prediction == gold != ABSTAIN
            counts["false_fill"] += prediction != ABSTAIN and gold == ABSTAIN
            predictions.append({**row, "prediction": prediction, "reachable": gold in candidates})
    return {"n": len(rows), "seconds": monotonic() - started, **dict(counts), "predictions": predictions}


def main(args):
    started = monotonic()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Choose output inside the task sessions directory")
    output.mkdir(parents=True, exist_ok=True)
    torch, tok, model = setup(config["revision"])
    tok.padding_side = "left"
    torch.manual_seed(config["seed"])
    rng = Random(config["seed"])
    rows = read_tsv(config[args.split])
    from peft import LoraConfig, PeftModel, get_peft_model
    initial_adapter = config.get("initial_adapter")
    if initial_adapter:
        model = PeftModel.from_pretrained(model, TASK / initial_adapter,
                                         is_trainable=not args.adapter)
    baseline = evaluate(torch, tok, model, rows)
    print(f"Baseline measurements: {baseline['correct']}/{baseline['n']}", flush=True)
    if args.adapter:
        if initial_adapter:
            model.load_adapter(output / args.adapter, adapter_name="challenger")
            model.set_adapter("challenger")
        else:
            model = PeftModel.from_pretrained(model, output / args.adapter)
    else:
        if args.split != "development":
            raise ValueError("Use a saved adapter for confirmation")
        curriculum = read_tsv(config["training"])
        if not initial_adapter:
            model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=8, lora_alpha=16,
                target_modules=["q_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
            ))
        if config.get("activation_checkpointing"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["lr"])
        model.train()
        for step in range(config["steps"]):
            if step % len(curriculum) == 0:
                rng.shuffle(curriculum)
            row = curriculum[step % len(curriculum)]
            candidates, logits = scores(torch, tok, model, row)
            if row["value"] not in candidates or len(candidates) == 1:
                raise ValueError(f"Invalid training choice: {row}")
            target = torch.tensor([candidates.index(row["value"])], device="cuda")
            loss = torch.nn.functional.cross_entropy(logits[None], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 32 == 0:
                print(f"Step {step + 1}: loss {loss.item():.3f}", flush=True)
        model.save_pretrained(output / "adapter")
    challenger = evaluate(torch, tok, model, rows)
    print(f"Adapted measurements: {challenger['correct']}/{challenger['n']}", flush=True)
    result = {"split": args.split, "baseline": baseline, "challenger": challenger,
              "model": config["model"], "revision": config["revision"], "seconds_total": monotonic() - started,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seed": config["seed"],
              "dataset_sha256": {key: digest(TASK / config[key]) for key in ("training", args.split)}}
    (output / f"{args.split}-paired.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="development", choices=("development", "confirmation"))
    parser.add_argument("--adapter")
    main(parser.parse_args())
