"""Aggregate the paired outcomes of disjoint frozen confirmation panels."""

from collections import Counter, defaultdict
import json
from statistics import fmean

from framework.datasets.registry import read_jsonl
from framework.methodology.state import digest, read_json
from long_trial import select_synthetic_rows
from title_trial import quality


def diagnostic_rows(path):
    with path.open("rb") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n"):
                    raise
                # A deadline can interrupt the final append before its newline.


def summarize(root, task, progress, corpus, *, suite="sample-confirmation"):
    source_rows = read_jsonl(corpus)
    dataset = {row["id"]: row for row in source_rows if row["label_status"] != "unresolved"}
    checksum = digest(corpus)
    paired = {}
    panels = []
    signature = None
    for measurement in progress["rounds"]:
        if measurement.get("synthetic") != suite:
            continue
        number = measurement["round"]
        config = read_json(task / "experiments/configs" / f"{progress['session']}-{number:02}.json")
        settings = {key: config[key] for key in (
            "reference", "challenger", "standalone_release", "standalone_arm", "sample_seed", "synthetic_sha256"
        )}
        settings["recorded_reference"] = config.get("recorded_reference")
        if signature is None:
            signature = settings
        if signature != settings or checksum != config["synthetic_sha256"]:
            raise ValueError("A confirmation panel changed the frozen comparison")
        if config["sample_offset"] != len(paired):
            raise ValueError("Confirmation panels must continue from the last paired record")
        if "diagnostics" not in measurement:
            panels.append({"round": number, "offset": config["sample_offset"], "paired": 0})
            continue
        artifact = measurement["diagnostics"]
        file = root / artifact["path"]
        if digest(file) != artifact["sha256"]:
            raise ValueError("Confirmation diagnostics differ from the recorded checksum")
        sides = defaultdict(dict)
        for entry in diagnostic_rows(file):
            if entry["suite"] != "synthetic":
                continue
            key, method = entry["key"], entry["method"]
            if key not in dataset or key in paired or method in sides[key]:
                raise ValueError(f"Unexpected or repeated confirmation outcome: {key}")
            if (entry["expected"] != dataset[key]["expected"]
                    or entry["case_group"] != dataset[key]["group"]):
                raise ValueError(f"Confirmation label or group differs for {key}")
            sides[key][method] = entry
        complete = {key: value for key, value in sides.items() if set(value) == {"reference", "challenger"}}
        if len(sides) - len(complete) > 1:
            raise ValueError("An interrupted panel left more than one unpaired record")
        if len(complete) > config["sample_size"]:
            raise ValueError("A confirmation run exceeded its configured panel")
        end = config["sample_offset"] + len(complete)
        order = [] if end == 0 else select_synthetic_rows(source_rows, end, config["sample_seed"])
        if list(complete) != [row["id"] for row in order[config["sample_offset"]:end]]:
            raise ValueError("Confirmation results differ from the recorded panel order")
        paired.update(complete)
        panels.append({"round": number, "offset": config["sample_offset"], "paired": len(complete)})

    metrics = {}
    strata = {arm: defaultdict(list) for arm in ("reference", "challenger")}
    for arm in strata:
        measurements, groups = [], defaultdict(list)
        for key, outcomes in paired.items():
            row, prediction = dataset[key], outcomes[arm]
            expected, leaf = row["expected"], prediction["prediction"]
            case = (expected, leaf == expected, prediction["status"], leaf, prediction["candidates"])
            measurements.append(case)
            if expected:
                groups[row["group"]].append(leaf == expected)
            for label in ("source_profile", "format", "evidence_case", "segment"):
                strata[arm][f"{label}/{row[label]}"].append(case)
        metrics[arm] = {
            **quality(measurements), "eligible_groups": len(groups),
            "equal_group_weight_exact": fmean(fmean(values) for values in groups.values()) if groups else None,
        }
    flips = Counter()
    for key, outcomes in paired.items():
        expected = dataset[key]["expected"]
        if expected:
            wins = [arm for arm, output in outcomes.items() if output["prediction"] == expected]
            flips["both" if len(wins) == 2 else wins[0] if wins else "neither"] += 1
    return {
        "records": len(paired), "target": len(dataset), "groups": len({dataset[key]["group"] for key in paired}),
        "panels": panels, "metrics": metrics, "exact_outcome_pairs": dict(flips),
        "breakdowns": {arm: {name: quality(entries) for name, entries in bucket.items()} for arm, bucket in strata.items()},
    }
