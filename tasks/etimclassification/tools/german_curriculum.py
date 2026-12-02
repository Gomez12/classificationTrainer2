"""Prepare German catalog-derived LoRA decisions and dev menus without supplier training."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from runtime.decisions import CLASS_CHOICES, UNKNOWN, class_prompt, label
from tools.prepare_cases import ARTIFACTS, read_rows, write_rows
from tools.retrieval_session import checksum, german_aliases


def decision(catalogs, row, evidence, menu):
    expected = row["class_id"]
    target = expected if expected in menu else None
    prompt = class_prompt(catalogs[row["version"]], row["version"], evidence, menu, row["locale"])
    return {**row, "kind": "class", "options": menu, "target": target, "prompt": prompt,
            "answer": CLASS_CHOICES[menu.index(expected)] if target else UNKNOWN}


def training_data(catalogs, source, aliases, seed, retention, limit):
    rng = Random(seed)
    groups = {}
    native = []
    originals = []
    for row in source:
        if row["kind"] != "class":
            continue
        if row["locale"] == "de":
            native.append(row)
            continue
        if row["class_id"] in row["options"] and row["source"] == "IXF-derived synthetic":
            originals.append(row)
            groups.setdefault(row["group_id"], []).append(row)
    german = []
    group_ids = list(groups)
    rng.shuffle(group_ids)
    for group in group_ids:
        options = groups[group]
        rng.shuffle(options)
        row = next((item for item in options if label(
            catalogs[item["version"]]["Class"][item["class_id"]], "en") in aliases), None)
        if not row:
            continue
        catalog = catalogs[row["version"]]
        description = aliases[label(catalog["Class"][row["class_id"]], "en")]
        menu = list(row["options"])
        if rng.random() < .10:
            menu.remove(row["class_id"])
        rng.shuffle(menu)
        german.append(decision(catalogs, {**row, "locale": "de", "source": "IXF German aliases synthetic"},
                               description, menu))
        if len(german) == limit:
            break
    keep = rng.sample(originals, min(retention, len(originals)))
    return german + native + keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_bytes())
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_bytes())
    inputs = (config["source"], config["development"])
    for spec in inputs:
        if checksum(ARTIFACTS / spec["path"]) != spec["sha256"]:
            raise ValueError(f'Input changed: {spec["path"]}')
    source = read_rows(inputs[0]["path"])
    rows = training_data(catalogs, source, german_aliases(config), config["seed"],
                         config["retention"], config["limit"])
    names = [config["id"] + ".jsonl", config["id"] + "-dev.jsonl"]
    write_rows(names[0], rows)
    print("Training decisions", len(rows), "groups", len({r["group_id"] for r in rows}),
          "families", len({r["catalog_group"] for r in rows}), dict(Counter(r["locale"] for r in rows)),
          "SHA-256", checksum(ARTIFACTS / names[0]), flush=True)
    development = json.loads((ARTIFACTS / inputs[1]["path"]).read_bytes())["rows"]
    core = ("id", "version", "class_id", "group_id", "catalog_group", "locale", "source")
    dev = [decision(catalogs, {key: row[key] for key in core}, row["evidence"],
                    row["menus"][config["development_arm"]]) for row in development]
    write_rows(names[1], dev)
    print("Development decisions", len(dev), "SHA-256", checksum(ARTIFACTS / names[1]), flush=True)


if __name__ == "__main__":
    main()
