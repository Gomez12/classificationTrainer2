"""Prepare paired blind review and summarize keyed Teacher annotations."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
import re
from statistics import mean
import sys
from tempfile import NamedTemporaryFile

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
        paired = Counter()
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
            paired[values["candidate"], values["expanded"]] += 1
        results[metric] = {
            "requests": len(expected), "groups": len(differences),
            "correct": {name: sum(values) for name, values in scores.items()},
            "candidate_delta": mean(v for group in differences.values() for v in group),
            "cluster_bootstrap_interval": clustered_delta(differences),
            "paired_outcomes": {
                "candidate_only": paired[1, 0], "expanded_only": paired[0, 1],
                "both_pass": paired[1, 1], "neither_passes": paired[0, 0],
            },
            "directions": {
                direction: {"requests": len(values["expanded"]),
                            "correct": {arm: sum(outcomes) for arm, outcomes in values.items()}}
                for direction, values in sorted(directions.items())
            },
        }
    return {"panel": key["panel"], "predictions_sha256": key["predictions_sha256"],
            "annotations_sha256": digest(review_file), "results": results}


def annotate(review_file, start, lines):
    with review_file.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        fields, cases = reader.fieldnames, list(reader)
    entries = [line.strip().split(maxsplit=2) for line in lines if line.strip()]
    if not 0 <= start < len(cases) or start + len(entries) > len(cases) or not entries:
        raise ValueError("Annotation range is outside the review panel")
    for entry, case in zip(entries, cases[start:start + len(entries)], strict=True):
        if len(entry) < 2 or any(not re.fullmatch(r"[01]{4}", flag) for flag in entry[:2]):
            raise ValueError("Enter four binary marks for each side, followed by an optional note")
        if any(case[f"{side}_{metric}"] for side in ("left", "right") for metric in METRICS):
            raise ValueError(f"Case {case['case']} is already annotated")
        for side, flags in zip(("left", "right"), entry[:2], strict=True):
            for metric, flag in zip(METRICS, flags, strict=True):
                case[f"{side}_{metric}"] = flag
        case["notes"] = entry[2] if len(entry) == 3 else ""
    with NamedTemporaryFile(dir=review_file.parent, prefix=".blind-review-", delete=False, mode="w",
                            encoding="utf-8", newline="") as stream:
        temporary = Path(stream.name)
        try:
            output = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
            output.writeheader()
            output.writerows(cases)
            stream.flush()
            temporary.replace(review_file)
        finally:
            temporary.unlink(missing_ok=True)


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
    mark = commands.add_parser("annotate")
    mark.add_argument("review", type=Path)
    mark.add_argument("--start", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.panel, args.review, args.key)
    elif args.command == "score":
        write_json(args.output, score(args.review, args.key))
    else:
        annotate(args.review, args.start, sys.stdin)


if __name__ == "__main__":
    main()
