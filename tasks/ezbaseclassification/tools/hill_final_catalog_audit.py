"""Audit the selected recipe's actual matched outputs and paired changes."""

import argparse
import json
from math import comb
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_rank_margin import choose
from hill_weight_policy_compare import hierarchy
from teacher import CATALOG, FOLDER, RELEASE, update_current


def paired_p_value(gains, losses):
    total = gains + losses
    return min(1.0, 2 * sum(comb(total, i) for i in range(min(gains, losses) + 1)) / 2**total)


def validate_outputs(arm, catalog, leaves):
    issued = 0
    for row in arm:
        labels = [path for path in (row["expected"], row["prediction"], *row["menu"]) if path]
        if set(labels) - leaves:
            raise ValueError(f"Unknown level-four category in {row['id']}")
        if predicted := row["prediction"]:
            if predicted not in row["menu"]:
                raise ValueError(f"Unlisted prediction in {row['id']}")
            payload = catalog.result(predicted, "nl-NL")
            path = "/".join(payload[f"Classification{i}Id"] for i in range(1, 5))
            labels = [payload[f"Classification{i}Description"] for i in range(1, 5)]
            if path != predicted or labels != catalog.labels(predicted, "nl-NL") or not all(labels):
                raise ValueError(f"Invalid catalog output hierarchy in {row['id']}")
            issued += 1
    return issued


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    leaves = set(catalog.leaves)
    policy = read_json(ROOT / config["policy"])["policies"]["ranked"]
    audits = {}
    for name, sample in config["panels"].items():
        with (ROOT / sample["trace"]).open(encoding="utf-8") as stream:
            pairs = list(map(json.loads, stream))
        left = [row[sample["original"]] for row in pairs]
        right = [row[sample["candidate"]] for row in pairs]
        if sample["apply_rank_policy"]:
            right = [choose(row, policy) for row in right]
        fields = ("id", "group", "expected", "language")
        if (len(left) != sample["records"] or len({row["group"] for row in left}) != len(left)
                or any(tuple(a[k] for k in fields) != tuple(b[k] for k in fields) for a, b in zip(left, right))):
            raise ValueError("Final paired audit requires matching and independent family groups")
        effects = paired_measures(zip(left, right))
        shifts = effects["eligible"]
        audits[name] = {"records": len(left), "original": summarize(left), "candidate": summarize(right),
                        "original_hierarchy": hierarchy(left), "candidate_hierarchy": hierarchy(right),
                        "valid_payloads": validate_outputs(left, catalog, leaves) + validate_outputs(right, catalog, leaves),
                        "paired": effects, "two_sided_exact_p": paired_p_value(shifts["correct_gains"], shifts["correct_regressions"])}
    report = {"catalog": catalog.version, "panels": audits, "invalid_paths": 0,
              "verified_payloads": sum(row["valid_payloads"] for row in audits.values()),
              "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase="Verified the matched catalog predictions and their exact hierarchy",
                   hill_metrics={"verified catalog payloads": report["verified_payloads"], "invalid catalog paths": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
