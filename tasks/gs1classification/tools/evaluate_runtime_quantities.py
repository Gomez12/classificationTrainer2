"""Compare exact quantity decisions using the complete GS1 trade item runtime."""

import argparse
from collections import Counter
from decimal import Decimal
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, ProductText, result


def evaluate(config, cases):
    engine = Engine(config, with_enrichment=True, requirements_profile=None)
    args = SimpleNamespace(target_market=None, requirements_profile=None, same_packaging=False)
    counts = Counter(correct=0, supported=0, false_fill=0)
    predictions = []
    for ordinal, case in enumerate(cases, 1):
        row = {"product_id": case.get("product_id") or str(ordinal),
               "source": case.get("source_locator") or "frozen_quantity_panel", "ordinal": ordinal,
               "evidence": {case["locale"]: case["evidence"]}}
        if quantity_evidence := case.get("quantity_evidence"):
            row["quantity_evidence"] = quantity_evidence
        outcome = result(engine, row, args)
        actual = next((field for field in outcome["trade_item_fields"]
                       if field["bms_id"] == case["field"]), None)
        prediction = (f"{Decimal(str(actual['value'])).normalize():f} {actual['unit_code']}"
                      if actual else ABSTAIN)
        checked_evidence = quantity_evidence if config.get("xml_property_units") else None
        if actual and (actual["source_locator"] != outcome["source_locator"]
                       or actual["evidence_excerpt"] not in ProductText.clean(checked_evidence or case["evidence"])):
            raise ValueError("Runtime quantity lost its source evidence")
        expected = case["value"]
        counts["correct"] += prediction == expected
        counts["supported"] += prediction == expected != ABSTAIN
        counts["false_fill"] += expected == ABSTAIN != prediction
        predictions.append({**case, "prediction": prediction, "brick": outcome["brick_code"]})
    torch = engine.torch
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"n": len(cases), **counts, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write the evaluation under task sessions")
    cases = read_tsv(args.panel)
    if not cases:
        raise ValueError("Use a reviewed and nonempty quantity panel")
    receipt = {"panel_sha256": digest(TASK / args.panel)}
    for name in ("baseline", "challenger"):
        path = TASK / getattr(args, name)
        receipt[name + "_sha256"] = digest(path)
        scores = evaluate(json.loads(path.read_text()), cases)
        receipt[name] = scores
        print(name, {key: value for key, value in scores.items() if key != "predictions"}, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
