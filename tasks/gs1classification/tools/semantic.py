"""Fit and evaluate constrained semantic GPC decisions with an approved LFM3 model."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
from random import Random
from string import ascii_uppercase
import sys
from time import monotonic

from catalog import TASK, load_catalog

ASSETS = TASK / "assets"
LETTERS = ascii_uppercase + "xyz"
ABSTAIN = "abstain"


def read_tsv(path):
    with (TASK / path).open(encoding="utf-8", errors="surrogateescape", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def setup(revision, device="cuda"):
    if not os.environ.get("GS1_USE_VENV_PACKAGES"):
        for package in ("teacher-transformers", "teacher-peft", "teacher-accelerate"):
            sys.path.insert(0, str(ASSETS / "python" / package))
    for name in ("HF_HOME", "HF_MODULES_CACHE", "XDG_CACHE_HOME", "TORCH_HOME",
                 "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ[name] = str(ASSETS / "cache" / name.lower())
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable on this machine.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal (MPS) is unavailable. Try --device cpu.")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "mps" or (device == "cpu" and sys.platform == "darwin"):
        dtype = torch.float16
    if device != "cuda":
        torch.set_num_threads(4)

    model_path = ASSETS / "models/lfm3-1.7b" / revision
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if sys.platform == "darwin":
        placement = {"device_map": {"": device}, "attn_implementation": "eager"}
    else:
        placement = {"attn_implementation": "sdpa"}
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True, dtype=dtype, **placement,
    )
    if sys.platform != "darwin":
        model.to(device)
    return torch, tok, model


def prompt(tokenizer, evidence, menu, catalog, enable_thinking):
    lines = []
    for key, code in zip(LETTERS, menu, strict=False):
        brick = catalog[code]
        includes = brick["includes"]
        # Remove the generic GS1 lead-in while preserving the substantive definition.
        for prefix in (
            "Includes any products that may be described/observed as ",
            "Includes any products that can be described/observed as ",
            "Includes all products described/observed as ",
        ):
            includes = includes.removeprefix(prefix)
        lines.append(f"{key}. {brick['title']} — {includes[:115]}")
    lines.append("0. Insufficient evidence or none of these bricks.")
    messages = [
        {"role": "system", "content": "Select the GS1 GPC brick for the actual product sold. "
         "Read the meaning of the description in its language. A part or consumable has its own brick. "
         "Respond with just the option symbol."},
        {"role": "user", "content": "\n".join(lines) + "\n\nProduct evidence: " + evidence[:500]},
    ]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=enable_thinking)
    return tokenizer(prefix, add_special_tokens=False, return_tensors="pt").input_ids.cuda()


def option_tokens(tok, count):
    labels = LETTERS[:count] + "0"
    ids = [tok.encode(label, add_special_tokens=False) for label in labels]
    if any(len(tokens) != 1 for tokens in ids) or len({t[0] for t in ids}) != len(ids):
        raise ValueError(f"Choice symbols must have unique single tokens: {ids}")
    return [tokens[0] for tokens in ids]


def decision(model, input_ids, ids):
    return model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()


def evaluate(torch, tokenizer, model, rows, bricks, catalog, seed, enable_thinking):
    started = monotonic()
    model.eval()
    ids = option_tokens(tokenizer, len(bricks))
    metrics = Counter()
    predictions = []
    with torch.inference_mode():
        for ix, row in enumerate(rows):
            menu = list(bricks)
            Random(seed + ix).shuffle(menu)
            scores = decision(model, prompt(tokenizer, row["evidence"], menu, catalog, enable_thinking), ids)
            index = int(scores.argmax())
            outcome = [*menu, ABSTAIN][index]
            metrics["correct"] += int(outcome == row["brick"])
            metrics["abstained"] += int(outcome == ABSTAIN)
            predictions.append({**row, "prediction": outcome, "position": index,
                                "expected_position": [*menu, ABSTAIN].index(row["brick"])})
    return {"n": len(rows), **dict(metrics), "seconds": monotonic() - started,
            "predictions": predictions}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main(args):
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("The experimental output must be stored in the task sessions directory")
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    torch, tok, model = setup(config["revision"])
    torch.manual_seed(config["seed"])
    catalog = load_catalog()
    curriculum = read_tsv(config["training"])
    bricks = sorted({row["brick"] for row in curriculum} - {ABSTAIN})
    if any(code not in catalog for code in bricks):
        raise ValueError("A training code is absent from the pinned GPC catalog")
    rows = read_tsv(config[args.split])
    ids = option_tokens(tok, len(bricks))
    enable_thinking = config.get("enable_thinking", True)
    baseline = evaluate(torch, tok, model, rows, bricks, catalog, config["seed"], enable_thinking)
    print(f"Pretrained: {baseline['correct']}/{baseline['n']}", flush=True)
    (output / f"{args.split}-baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")

    from peft import LoraConfig, PeftModel, get_peft_model
    if args.adapter:
        model = PeftModel.from_pretrained(model, output / args.adapter)
    else:
        if args.split != "development":
            raise ValueError("Training requires the development split")
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16,
            target_modules=["q_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        ))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW((w for w in model.parameters() if w.requires_grad), lr=5e-5)
        train_rows = [(row["brick"], row[locale]) for row in curriculum for locale in ("en", "nl", "fr")]
        rng = Random(config["seed"])
        model.train()
        losses = []
        for step in range(config["steps"]):
            if step % len(train_rows) == 0:
                rng.shuffle(train_rows)
            code, evidence = train_rows[step % len(train_rows)]
            menu = rng.sample(bricks, len(bricks))
            logits = decision(model, prompt(tok, evidence, menu, catalog, enable_thinking), ids)
            target = [*menu, ABSTAIN].index(code)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_((w for w in model.parameters() if w.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if (step + 1) % 12 == 0:
                print(f"Step {step + 1}: mean loss {sum(losses[-12:]) / 12:.3f}", flush=True)
        model.save_pretrained(output / "adapter")
        (output / "training-loss.json").write_text(json.dumps(losses) + "\n")
    challenger = evaluate(torch, tok, model, rows, bricks, catalog, config["seed"], enable_thinking)
    print(f"LoRA: {challenger['correct']}/{challenger['n']}", flush=True)
    results = {"split": args.split, "bricks": len(bricks), "baseline": baseline,
               "challenger": challenger, "model": config["model"], "revision": config["revision"],
               "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
               "seconds_total": monotonic() - started, "seed": config["seed"],
               "dataset_sha256": {key: digest(TASK / config[key]) for key in ("training", args.split)}}
    (output / f"{args.split}-paired.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="development", choices=("development", "confirmation"))
    parser.add_argument("--adapter")
    main(parser.parse_args())
