"""Train a semantic GPC attribute selector conditioned on an independently supplied brick."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import monotonic

from catalog import TASK, load_catalog
from semantic import ABSTAIN, ASSETS, digest, read_tsv, setup

PLACEHOLDERS = {"30002515", "30002518"}


def options(catalog, row):
    brick = catalog[row["brick"]]
    attribute = brick["attributes"][row["attribute"]]
    values = {code: title for code, title in attribute["values"].items() if code not in PLACEHOLDERS}
    if row.get("value", ABSTAIN) not in values | {ABSTAIN: ""}:
        raise ValueError(f"Invalid attribute label: {row}")
    return brick["title"], attribute["title"], values


def selection(torch, tok, model, evidence, brick, attribute, values):
    messages = []
    for title in [*values.values(), None]:
        question = (f"Does the evidence establish {attribute} = {title}?"
                    if title is not None else f"Is there insufficient evidence to establish {attribute}?")
        messages.append([
            {"role": "system", "content": "Evaluate what the product evidence explicitly supports. "
             "Answer Yes or No. Do not assume a missing value."},
            {"role": "user", "content": f"Brick: {brick}\nEvidence: {evidence}\n{question}"},
        ])
    prompts = [tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for message in messages]
    inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(next(model.parameters()).device)
    answer = [tok.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    if any(len(seq) != 1 for seq in answer):
        raise ValueError("Expected single-token Yes and No answers")
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return logits[:, answer[0][0]] - logits[:, answer[1][0]]


def evaluate(torch, tok, model, rows, catalog):
    started = monotonic()
    metrics = Counter(correct=0, emitted=0, supported=0, expected=0, false_fill=0, missed=0)
    predictions = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            brick, attribute, values = options(catalog, row)
            scores = selection(torch, tok, model, row["evidence"], brick, attribute, values)
            prediction = [*values, ABSTAIN][int(scores.argmax())]
            gold = row["value"]
            metrics["correct"] += int(prediction == gold)
            metrics["emitted"] += int(prediction != ABSTAIN)
            metrics["expected"] += int(gold != ABSTAIN)
            metrics["supported"] += int(prediction == gold != ABSTAIN)
            metrics["false_fill"] += int(prediction != ABSTAIN and gold == ABSTAIN)
            metrics["missed"] += int(prediction == ABSTAIN and gold != ABSTAIN)
            predictions.append({**row, "prediction": prediction})
    return {"n": len(rows), **dict(metrics), "seconds": monotonic() - started,
            "predictions": predictions}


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
    catalog = load_catalog()
    rows = read_tsv(config[args.split])
    from peft import LoraConfig, PeftModel, get_peft_model
    initial_adapter = config.get("initial_adapter")
    if initial_adapter:
        model = PeftModel.from_pretrained(model, TASK / initial_adapter,
                                         is_trainable=not args.adapter)
    baseline = evaluate(torch, tok, model, rows, catalog)
    print(f"Baseline attributes: {baseline['correct']}/{baseline['n']}", flush=True)

    if args.adapter:
        if initial_adapter:
            model.load_adapter(output / args.adapter, adapter_name="challenger")
            model.set_adapter("challenger")
        else:
            model = PeftModel.from_pretrained(model, output / args.adapter)
    else:
        if args.split != "development":
            raise ValueError("Use the saved adapter for a frozen evaluation")
        curriculum = read_tsv(config["training"])
        if not initial_adapter:
            model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=8, lora_alpha=16,
                target_modules=["q_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
            ))
        if config.get("activation_checkpointing"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["lr"])
        model.train()
        losses = []
        for step in range(config["steps"]):
            if step % len(curriculum) == 0:
                rng.shuffle(curriculum)
            row = curriculum[step % len(curriculum)]
            brick, attribute, values = options(catalog, row)
            scores = selection(torch, tok, model, row["evidence"], brick, attribute, values)
            label = [*values, ABSTAIN].index(row["value"])
            loss = torch.nn.functional.cross_entropy(scores[None, :], torch.tensor([label], device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if (step + 1) % 24 == 0:
                print(f"Step {step + 1}: mean loss {sum(losses[-24:]) / 24:.3f}", flush=True)
        model.save_pretrained(output / "adapter")
        (output / "training-loss.json").write_text(json.dumps(losses) + "\n")
    challenger = evaluate(torch, tok, model, rows, catalog)
    print(f"Adapted attributes: {challenger['correct']}/{challenger['n']}", flush=True)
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
