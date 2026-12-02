"""Recover independent verified query–class pairs from a locked class curriculum."""

import argparse
from collections import Counter

from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def pairs(rows):
    for row in rows:
        if row.get("proposed_class") != row["class_id"]:
            continue
        evidence = next((line.removeprefix("Product: ") for line in row["prompt"].splitlines()
                         if line.startswith("Product: ")), "")
        if evidence:
            keys = ("id", "class_id", "group_id", "catalog_group", "version", "locale", "source", "split")
            yield {**{key: row[key] for key in keys}, "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    held = [row for spec in cfg["held"] for row in checked_rows(spec)]
    held_groups = {row["group_id"] for row in held}
    held_parents = {row.get("parent_group", row["group_id"]) for row in held}
    training = checked_rows(cfg["training"])
    if held_groups & {row["group_id"] for row in training} or held_parents & {
        row.get("parent_group", row["group_id"]) for row in training
    }:
        raise ValueError("Retrieval training overlaps a held-out product or manufacturer group")
    data = {"training": list(pairs(training)), "retention": list(pairs(checked_rows(cfg["retention"])))}
    report = {}
    for name, rows in data.items():
        filename = f'{cfg["id"]}-{name}.jsonl'
        groups = {row["group_id"] for row in rows}
        if len(groups) != len(rows):
            raise ValueError("A query group contains multiple confirmed target classes")
        write_rows(filename, rows)
        report[name] = {"path": filename, "sha256": checksum(ARTIFACTS / filename), "rows": len(rows),
                        "sources": Counter(row["source"] for row in rows),
                        "locales": Counter(row["locale"] for row in rows),
                        "releases": Counter(row["version"] for row in rows)}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
