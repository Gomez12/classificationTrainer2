"""Select distinct protected-safe families for catalog order-consistency training."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_breadth_dataset import balanced
from teacher_wide_numeric import WIDTH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH:
        raise ValueError("Expected the fixed 200 choices")

    prior = read_json(ROOT / config["exclusions"])
    protected = set(prior["family_ids"])
    blocked = set(prior["blocked_leaves"])
    used = set()
    phases = []
    for cohort in config["cohorts"]:
        cases = {}
        for name in cohort["files"]:
            for row in read_json(ROOT / name):
                if row["family"] in protected | used:
                    continue
                if row["origin"] not in cohort["origin"] or bool(row["target"]) != cohort["positive"]:
                    continue
                if cohort.get("source") and row["source"] not in cohort["source"]:
                    continue
                if row["source_leaf"] in blocked or any(leaf in blocked or leaf.rsplit("/", 1)[0] in protected
                                                        for leaf in row["paths"]):
                    raise ValueError("An evaluation family or leaf entered the candidate menu")
                cases.setdefault(row["family"], row)
        chosen = [cases[key] for key in balanced(cases, config["seed"])][:cohort["limit"]]
        used.update(row["family"] for row in chosen)
        phases.append((cohort["id"], chosen))

    rows = [row for _, samples in phases for row in samples]
    order = Random(config["seed"])
    order.shuffle(rows)
    if len(used) != len(rows) or len(rows) < config["minimum_rows"]:
        raise ValueError("The order curriculum has inadequate family breadth")
    if any(len(row["paths"]) != WIDTH or len(set(row["paths"])) != WIDTH for row in rows):
        raise ValueError("Training must use every one of 200 choices")
    output = ROOT / config["output"]
    write_json(output, rows)
    write_json(output.with_name(output.stem + "-manifest.json"), {
        "width": WIDTH, "families": len(rows), "languages": Counter(row["language"] for row in rows),
        "branches": len({row["family"].split("/")[0] for row in rows}),
        "phase_counts": {name: len(chosen) for name, chosen in phases}, "sha256": digest(output),
    })


if __name__ == "__main__":
    main()
