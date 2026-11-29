"""Compare frozen preview results within the same original supplier product ID."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def decision(row):
    return row["prediction"], row["status"], (row["reason"] or {}).get("Code")


def measure(receipt):
    source = {row["id"]: row for row in rows(receipt["panel"])}
    outcomes = {row["id"]: row for row in rows(receipt["accepted"])}
    if source.keys() != outcomes.keys():
        raise ValueError("The source variants and captured decisions have different identities")
    groups = defaultdict(list)
    for key, row in source.items():
        scored = outcomes[key]
        if any(row[field] != scored[field] for field in ("expected", "group", "menu", "language", "format")):
            raise ValueError("A format-specific output does not match its frozen evidence and menu")
        groups[row["group"]].append((row, scored))

    counts, evidence_comparisons, deltas, changed = defaultdict(Counter), defaultdict(Counter), defaultdict(list), []
    for identity, members in groups.items():
        sku_and_label = {(row["supplier"], row["product_id"], row["expected"], row["format_relation"])
                         for row, _ in members}
        if len(sku_and_label) != 1 or len({row["format"] for row, _ in members}) != len(members):
            raise ValueError("A same-article comparison mixes supplier identities or repeats a layout")
        vendor, sku, expected, stratum = next(iter(sku_and_label))
        selected = {decision(scored) for _, scored in members}
        paths = {scored["prediction"] for _, scored in members}
        counts[vendor].update({"groups": 1, "same_path_all_formats": len(paths) == 1,
                               "same_decision_all_formats": len(selected) == 1,
                               "verified_exact_groups": bool(expected),
                               "verified_exact_in_all_formats": bool(expected and paths == {expected}),
                               "verified_exact_in_some_formats": bool(expected and expected in paths)})
        for (left, first), (right, second) in combinations(members, 2):
            same_prompt = first["reference_key"] is not None and first["reference_key"] == second["reference_key"]
            same_evidence = (left["evidence"], left["language"]) == (right["evidence"], right["language"])
            same_choice = decision(first) == decision(second)
            if same_prompt and (first["scores"] != second["scores"] or not same_choice):
                raise ValueError("Identical model input and ordered choices produced divergent results")
            if same_evidence and (first["reference_key"] != second["reference_key"] or not same_choice
                                  or first["confidence"] != second["confidence"]):
                raise ValueError("Identical original evidence produced different runtime confidence")
            counter = evidence_comparisons[vendor]
            counter.update({"format_pairs": 1, "identical_evidence": same_evidence, "identical_prompt": same_prompt,
                            "identical_menu_order": first["menu"] == second["menu"], "same_decision": same_choice})
            path = first["prediction"]
            if path and path == second["prediction"]:
                deltas[vendor].append(abs(first["confidence"] - second["confidence"]))
        if len(selected) > 1:
            changed.append({"id": identity, "supplier": vendor, "product_id": sku, "expected": expected,
                            "relation": stratum, "views": [{"id": row["id"], "format": row["format"],
                            "language": row["language"], "choice_locale": output["choice_locale"],
                            "prediction": output["prediction"], "status": output["status"],
                            "confidence": output["confidence"], "reason": output["reason"],
                            "evidence_characters": len(row["evidence"]), "exact_in_menu": expected in row["menu"]}
                            for row, output in members]})
    report = {vendor: {"groups": dict(group_counts), "pairs": dict(evidence_comparisons[vendor]),
                       "same_path_confidence": {"pairs": len(deltas[vendor]),
                                                "median_delta": median(deltas[vendor]) if deltas[vendor] else None,
                                                "maximum_delta": max(deltas[vendor], default=None)}}
              for vendor, group_counts in counts.items()}
    return report, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    receipt = read_json(ROOT / config["scores"])
    report, changed = measure(receipt)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": receipt["catalog"], "profile": receipt["confidence_profile"],
                        "comparison": report, "different_results": changed, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Verified paired decisions and confidence across native source formats",
                   hill_metrics={"supplier groups with differing outputs": len(changed)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
