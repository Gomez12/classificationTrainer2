"""Evaluate whether marking the literal quantity span helps the current semantic selector."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import monotonic

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv, setup
from semantic_attributes import selection

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from trade_fields import MEASUREMENT_NAMES, measurement_options


def marked_label(choice):
    excerpt = re.sub(r"\s+", " ", choice["evidence_excerpt"]).strip()
    return f"{choice['label']} (source wording: {excerpt})"


def evaluate(torch, tokenizer, model, rows, context):
    metrics = Counter(correct=0, emitted=0, supported=0, expected=0, false_fill=0)
    predictions = []
    started = monotonic()
    with torch.inference_mode():
        for row in rows:
            choices = measurement_options(row["evidence"])
            labels = {key: marked_label(choice) if context else choice["label"]
                      for key, choice in choices.items()}
            prediction = ABSTAIN
            if labels:
                scores = selection(torch, tokenizer, model, row["evidence"],
                                   "The individual listed trade item",
                                   MEASUREMENT_NAMES[row["field"]], labels)
                prediction = [*labels, ABSTAIN][int(scores.argmax())]
            expected = row["value"]
            metrics["correct"] += prediction == expected
            metrics["expected"] += expected != ABSTAIN
            metrics["emitted"] += prediction != ABSTAIN
            metrics["supported"] += prediction == expected != ABSTAIN
            metrics["false_fill"] += expected == ABSTAIN != prediction
            predictions.append({**row, "prediction": prediction})
    return {"n": len(rows), **dict(metrics), "seconds": monotonic() - started,
            "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write evaluation under task sessions")
    rows = read_tsv(config["panel"])
    if not rows:
        raise ValueError("Use a reviewed measurement panel")
    torch, tokenizer, model = setup(config["revision"])
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, TASK / config["quantity_adapter"],
                                     torch_device="cpu").eval()
    tokenizer.padding_side = "left"
    receipt = {"panel_sha256": digest(TASK / config["panel"])}
    for label, context in (("baseline", False), ("challenger", True)):
        receipt[label] = evaluate(torch, tokenizer, model, rows, context)
        print(label, {key: value for key, value in receipt[label].items() if key != "predictions"},
              flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
