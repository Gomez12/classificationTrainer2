"""Freeze a versioned product panel from the already verified metric hex bolt layout."""

import argparse
from collections import Counter, defaultdict
from random import Random

from tools.ordered_breadth_panels import normalized, typed
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def expected_fields(catalog, cls, evidence, version):
    parts = evidence.split(" | ")
    material = {"Steel": "EV000179", "A2 stainless steel": "EV000166"}[parts[1]]
    values = {"EF002169": material}
    if version == "7.0":
        values["EF001438"] = float(parts[-1].removeprefix("Length: ").removesuffix(" mm"))
    if not all(typed(catalog, cls, code, value) for code, value in values.items()):
        raise ValueError("The measured field does not fit the requested release")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    rng = Random(cfg["seed"])
    groups = defaultdict(list)
    for row in checked_rows(cfg["source"]):
        if row["source_key"] == "wurth":
            groups[row["group_id"]].append(row)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    panel = []
    for group in sorted(groups):
        item = rng.choice(groups[group])
        item = {**item, "source_key": "würth canada"}
        for version, catalog in catalogs.items():
            code = "EC002380" if version == "7.0" else "EC003861"
            cls = catalog["Class"][code]
            row = normalized(item, version, "confirmation")
            if not row["evidence"].startswith("Metric hex bolt | "):
                raise ValueError("The original table role is missing")
            panel.append({**row, "id": f'{row["id"]}:{version}', "class_id": code,
                          "catalog_group": cls["group"],
                          "features_expected": expected_fields(catalog, cls, row["evidence"], version)})
    filename = f'{cfg["id"]}.jsonl'
    write_rows(filename, panel)
    report = {"path": filename, "sha256": checksum(ARTIFACTS / filename), "groups": len(groups),
              "cases": len(panel), "versions": Counter(row["version"] for row in panel),
              "features": sum(len(row["features_expected"]) for row in panel)}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
