"""Reproduce the task-local curricula used for translation refinement."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, write_json


TASK = ROOT / "tasks/translation"
SESSIONS = TASK / "assets/sessions"
PREVIOUS = SESSIONS / "teacher-translation-5h-20261202"
PREPARATION = (
    ("supplier-context-clean-v1", "narrative-replay", 1400, 10),
    ("supplier-segments-v1", "segment-replay", 1250, 5),
    ("dgt-prose-balance-v1", "balanced-prose-replay", 320, 9),
)
VALUES = {
    "belt-inspection": [3, 5, 8], "mounting-slot": [6, 8, 10], "mandrel-change": [4, 5, 6, 8],
    "trolley-wire": [5, 10, 20], "wood-screw": [35, 45, 55, 65, 75], "service-air": [200, 400, 600, 800],
    "bracket-load": [15, 25, 35, 45, 60], "battery-latch": [1, 2, 3, 5], "grit-sequence": [40, 60, 80, 120, 150],
    "drive-socket": ["9,5", "12,7", "19"], "gauge-pair": ["0,1", "0,15", "0,25", "0,3"],
    "panel-spacing": [3, 4, 6, 8], "anchor-set": [8, 10, 12, 16, 20], "bin-divider": [280, 320, 400, 600],
    "ledger-count": [5, 8, 12, 24], "packing-bracket": [4, 5, 6, 8, 10],
}


def load(source):
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return reader.fieldnames, list(reader)


def save(destination, source, columns, rows):
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "source": source.relative_to(ROOT).as_posix(), "source_sha256": digest(source),
        "output_sha256": digest(destination), "rows": len(rows),
        "groups": len({row["group"] for row in rows}),
        "suppliers": len({row["supplier"] for row in rows if row.get("supplier")}),
    }


def replay_sample(rows, cap, minimum, fields, rng):
    candidates = [row for row in rows if min(len(row[key].split()) for key in fields) >= minimum]
    rng.shuffle(candidates)
    candidates.sort(key=lambda row: len(row.get("text", row.get("en", "")).split()) // 22, reverse=True)
    suppliers, groups, selected = Counter(), Counter(), []
    for row in candidates:
        supplier, group = row.get("supplier"), row["group"]
        if (supplier and suppliers[supplier] >= 42) or groups[group] >= 4:
            continue
        suppliers[supplier] += 1
        groups[group] += 1
        selected.append(row)
        if len(selected) == cap:
            break
    return selected


def fidelity_rows(rows):
    for row in rows:
        for value in VALUES[row["group"]]:
            number = str(value)
            yield {
                key: f"refine-fidelity-{text}" if key == "group" else text.format(
                    a=number.replace(",", ".") if key == "en" else number
                )
                for key, text in row.items()
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(SESSIONS):
        raise ValueError("Training data must remain in the task-local session directory")
    output.mkdir(parents=True, exist_ok=True)
    rng = Random(412)
    manifest = {}
    for original, name, cap, minimum in PREPARATION:
        source = PREVIOUS / f"{original}.tsv"
        columns, rows = load(source)
        fields = ("text", "reference") if "text" in columns else ("nl", "fr", "en", "de")
        selection = replay_sample(rows, cap, minimum, fields, rng)
        manifest[name] = save(output / f"{name}.tsv", source, columns, selection)
    source = TASK / "datasets/syntheticdata/refine-fidelity-templates-v1.tsv"
    columns, rows = load(source)
    manifest["fidelity-replay"] = save(output / "fidelity-replay.tsv", source, columns, list(fidelity_rows(rows)))
    write_json(output / "curriculum-manifest.json", {"seed": 412, "data": manifest})


if __name__ == "__main__":
    main()
