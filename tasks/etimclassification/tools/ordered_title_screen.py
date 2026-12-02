"""Assess exact product titles in development without changing shortlist width."""

import argparse
from collections import Counter
from time import monotonic

from tools.ordered_anchors import load_anchors, title_anchor
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checksum, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    rules = load_anchors(cfg["anchors"], catalogs)
    output = {}
    for spec in cfg["development"]:
        source = ARTIFACTS / spec["path"]
        if checksum(source) != spec["sha256"]:
            raise ValueError("Class development fingerprint changed")
        for name, record in read_json(source)["panels"].items():
            start = monotonic()
            arm = record["arms"]["challenger"]
            rows = arm.get("rows", record.get("rows"))
            incumbent = record["arms"]["incumbent"]["outcomes"] if spec.get("fresh_comparison") else arm["outcomes"]
            counts, details = Counter(), []
            for row, old, selected in zip(rows, incumbent, arm["outcomes"], strict=True):
                catalog = catalogs[row["version"]]["Class"]
                wide = row["menus"]["wide"]
                local = title_anchor(row["locale"], row["evidence"], wide, rules, secondary=True)
                global_role = title_anchor(row["locale"], row["evidence"], catalog, rules, secondary=True)
                scores = {"rc4": old["class_id"], "previous": selected["class_id"],
                          "within_pool": local or old["class_id"],
                          "catalog_role": global_role or old["class_id"]}
                expected = row["class_id"]
                counts.update(cases=1, triggered=global_role is not None,
                              exact_anchor=global_role == expected,
                              outside=global_role is not None and global_role not in wide,
                              correct_outside=global_role == expected and global_role not in wide)
                counts.update({key: answer == expected for key, answer in scores.items()})
                details.append({"version": row["version"], "expected": expected, "predictions": scores,
                                "anchor": global_role})
            key = spec["name"] + "/" + name
            output[key] = {"metrics": counts, "details": details,
                           "paired_cases_per_minute": len(rows)*60/(monotonic()-start)}
            print(key, counts, flush=True)
            save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": output})


if __name__ == "__main__":
    main()
