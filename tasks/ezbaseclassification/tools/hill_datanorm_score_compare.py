"""Measure exact outcomes and known incompatible issues on matched native source views."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def choice_status(row, path):
    if not path:
        return "review"
    if row["expected"]:
        return "exact" if row["expected"] == path else "known_wrong"
    return "known_wrong" if path in row["forbidden_paths"] else "unadjudicated"


def compare(receipt, alternative_view="datanorm-joined", include_bmecat=True, original_view="datanorm"):
    product = {row["id"]: row for row in rows(receipt["panel"])}
    scores = {row["id"]: row for row in rows(receipt["accepted"])}
    if product.keys() != scores.keys():
        raise ValueError("A source view is missing its recorded model output")
    arms, groups, shifts = defaultdict(Counter), defaultdict(dict), []
    for identity, row in product.items():
        score = scores[identity]
        if any(row[key] != score[key] for key in ("group", "menu", "expected", "format", "language")):
            raise ValueError("The captured result belongs to another source article")
        view = row["format"]
        observed = score["prediction"]
        status = choice_status(row, observed)
        if view in groups[row["group"]]:
            raise ValueError("The DATANORM comparison repeated an input view")
        groups[row["group"]][view] = {"prediction": observed, "confidence": score["confidence"],
                                      "result": status, "menu": row["menu"], "evidence": row["evidence"],
                                      "product_id": row["product_id"]}
        arms[view].update({"articles": 1, status: 1, "exact_expected": bool(row["expected"]),
                           "exact_offered": row["expected"] in row["menu"],
                           "wrong_confidence_at_least_0_8": status == "known_wrong" and score["confidence"] >= 0.8})
        if status in {"exact", "known_wrong"}:
            arms[view]["adjudicated_issued"] += 1
            arms[view]["squared_confidence_error"] += (score["confidence"] - (status == "exact")) ** 2
    required_views = {original_view, alternative_view}
    if include_bmecat:
        required_views.add("bmecat")
    classified, changes, delta = Counter(), [], []
    for identity, views in groups.items():
        if set(views) != required_views or len({v["product_id"] for v in views.values()}) != 1:
            raise ValueError("A comparison group must contain the required views of one original order number")
        original, joined = (views[name] for name in (original_view, alternative_view))
        classified[f"{original['result']} to {joined['result']}"] += 1
        if original["prediction"] == joined["prediction"] and original["prediction"]:
            difference = joined["confidence"] - original["confidence"]
            delta.append(difference)
            if abs(difference) > 0.15:
                shifts.append({"product_id": original["product_id"], "path": original["prediction"],
                               "known_status": original["result"], "original": original["confidence"],
                               "reconstructed": joined["confidence"]})
        if original["prediction"] != joined["prediction"]:
            changes.append({"group": identity, "views": views})
    return arms, classified, changes, shifts, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    receipt = read_json(ROOT / config["scores"])
    arms, transitions, changes, shifts, delta = compare(
        receipt, config.get("alternative_view", "datanorm-joined"), config.get("include_bmecat", True),
        config.get("original_view", "datanorm")
    )
    target = FOLDER / f"{config['id']}.json"
    write_json(target, {"catalog": receipt["catalog"], "profile": receipt["confidence_profile"],
                        "arms": arms, "paired_transitions": transitions, "changed_paths": changes,
                        "same_path_forecasts": {"cases": len(delta), "median_signed_change": median(delta) if delta else None,
                                                "median_absolute_change": median(map(abs, delta)) if delta else None,
                                                "maximum_absolute_change": max(map(abs, delta), default=None),
                                                "large_changes": shifts},
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Measured paired classification changes after restoring source title boundaries",
                   hill_metrics={"paired items": sum(transitions.values()), "changed paths": len(changes)},
                   provenance={"path": target.relative_to(ROOT).as_posix(),"sha256": digest(target)}, device="cpu")


if __name__ == "__main__":
    main()
