"""Prepare paired blind review and summarize keyed Teacher annotations."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from framework.methodology.state import digest, read_json, write_json

METRICS = ("meaning", "terminology", "fluent", "facts")


def prepare(predictions, panel, review_file, key_file):
    arms = read_json(predictions)[panel]
    candidate, baseline = arms["candidate"], arms["expanded"]
    keys = []
    with review_file.open("x", encoding="utf-8", newline="") as stream:
        fields = ["case", "group", "direction", "context", "source", "reference", "left", "right"]
        fields += [f"{side}_{metric}" for side in ("left", "right") for metric in METRICS]
        fields += ["notes"]
        writer = csv.DictWriter(stream, delimiter="\t", lineterminator="\n", fieldnames=fields)
        writer.writeheader()
        for i, (output, current) in enumerate(zip(candidate, baseline, strict=True)):
            properties = ("group", "sourcelanguage", "targetlanguage", "text", "reference")
            if not all(output[k] == current[k] for k in properties):
                raise ValueError("Candidate and reference predictions refer to different requests")
            identity = f'{output["group"]}|{output["sourcelanguage"]}|{output["targetlanguage"]}|{i}'
            left = "candidate" if sha256(identity.encode()).digest()[0] % 2 else "expanded"
            right = "candidate" if left == "expanded" else "expanded"
            case = f"{i:03d}"
            writer.writerow({"case": case, "group": output["group"], "context": output["context"],
                             "direction": f'{output["sourcelanguage"]}-{output["targetlanguage"]}',
                             "source": output["text"], "reference": output["reference"],
                             "left": arms[left][i]["translation"], "right": arms[right][i]["translation"]})
            keys.append({"case": case, "group": output["group"], "left": left, "right": right})
    write_json(key_file, {"panel": panel, "predictions_sha256": digest(predictions), "cases": keys})


def clustered_delta(groups):
    random = Random(31)
    by_group = list(groups.values())
    means = sorted(mean(value for group in random.choices(by_group, k=len(by_group)) for value in group)
                   for _ in range(2000))
    return [means[49], means[1949]]


def score(review_file, key_file):
    key = read_json(key_file)
    with review_file.open(encoding="utf-8", newline="") as stream:
        by_case = {row["case"]: row for row in csv.DictReader(stream, delimiter="\t")}
    expected = {row["case"] for row in key["cases"]}
    if set(by_case) != expected:
        raise ValueError("The annotations must include every blinded request")
    results = {}
    for metric in METRICS:
        scores = defaultdict(list)
        differences = defaultdict(list)
        directions = defaultdict(lambda: defaultdict(list))
        for entry in key["cases"]:
            case = by_case[entry["case"]]
            left, right = case[f"left_{metric}"], case[f"right_{metric}"]
            if left not in {"0", "1"} or right not in {"0", "1"}:
                raise ValueError(f"Missing binary {metric} review for case {entry['case']}")
            values = {entry["left"]: int(left), entry["right"]: int(right)}
            for name, value in values.items():
                scores[name].append(value)
                directions[case["direction"]][name].append(value)
            differences[entry["group"]].append(values["candidate"] - values["expanded"])
        results[metric] = {
            "requests": len(expected), "groups": len(differences),
            "correct": {name: sum(values) for name, values in scores.items()},
            "candidate_delta": mean(v for group in differences.values() for v in group),
            "cluster_bootstrap_interval": clustered_delta(differences),
            "directions": {
                direction: {"requests": len(values["expanded"]),
                            "correct": {arm: sum(outcomes) for arm, outcomes in values.items()}}
                for direction, values in sorted(directions.items())
            },
        }
    return {"panel": key["panel"], "predictions_sha256": key["predictions_sha256"],
            "annotations_sha256": digest(review_file), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("predictions", type=Path)
    build.add_argument("panel")
    build.add_argument("review", type=Path)
    build.add_argument("key", type=Path)
    aggregate = commands.add_parser("score")
    aggregate.add_argument("review", type=Path)
    aggregate.add_argument("key", type=Path)
    aggregate.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.panel, args.review, args.key)
    else:
        write_json(args.output, score(args.review, args.key))


if __name__ == "__main__":
    main()
