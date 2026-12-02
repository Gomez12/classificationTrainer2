"""Prepare bilingual class decisions on menus shaped like the proposed final selector."""

import argparse
from collections import Counter, defaultdict
from random import Random

from runtime.decisions import CLASS_LIMIT, UNKNOWN
from tools.compare_search import original_evidence
from tools.german_curriculum import decision
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.rank_lexicon import load as load_lexicon
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def training_case(row, catalogs, grouped, rng):
    release, code = row["version"], row["class_id"]
    options = [candidate for candidate in row["options"] if candidate != code]
    catalog = catalogs[release]
    family = grouped[release][row["catalog_group"]]
    additional = rng.sample(family, min(len(family), CLASS_LIMIT // 2))
    noise = rng.sample(list(catalog["Class"]), CLASS_LIMIT)
    options = [candidate for candidate in dict.fromkeys([*options, *additional, *noise]) if candidate != code]
    present = row["answer"] != UNKNOWN
    options = options[:CLASS_LIMIT - int(present)]
    if present:
        options.append(code)
    rng.shuffle(options)
    return decision(catalogs, row, original_evidence(row), options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalog = read_json(ARTIFACTS / "catalogs.json")
    display, _ = load_lexicon(config["lexicon"], catalog)
    grouped = {}
    for version, entries in catalog.items():
        grouped[version] = defaultdict(list)
        for code, entry in entries["Class"].items():
            grouped[version][entry["group"]].append(code)
    source = checked_rows(config["training"])
    rng.shuffle(source)
    training = []
    counts = Counter()
    for row in source:
        group = row["group_id"]
        if counts[group] >= 2 or (row["answer"] == UNKNOWN and rng.random() < .35):
            continue
        counts[group] += 1
        training.append(training_case(row, display, grouped, rng))
    spec = config["development"]
    path = ARTIFACTS / spec["path"]
    if checksum(path) != spec["sha256"]:
        raise ValueError("The matched final development menus changed")
    development = []
    for name, panel in read_json(path)["panels"].items():
        for row in panel["rows"]:
            meta = {key: row[key] for key in ("id", "group_id", "catalog_group", "version", "class_id", "source", "locale")}
            menu = row["menus"][config["development_arm"]]
            development.append({**decision(display, meta, row["evidence"], menu), "panel": name})
    if {row["group_id"] for row in training} & {row["group_id"] for row in development}:
        raise ValueError("Bilingual training overlaps supplier development")
    stats = {}
    for name, rows in (("training", training), ("development", development)):
        filename = config["id"] + ("-dev" if name == "development" else "") + ".jsonl"
        write_rows(filename, rows)
        stats[name] = {"path": filename, "sha256": checksum(ARTIFACTS / filename), "decisions": len(rows),
                       "groups": len({row["group_id"] for row in rows}),
                       "families": len({row["catalog_group"] for row in rows}),
                       "without_target": sum(row["answer"] == UNKNOWN for row in rows),
                       "locales": Counter(row["locale"] for row in rows)}
        print(name, stats[name], flush=True)
    save_json(ARTIFACTS / (config["id"] + "-summary.json"), stats)


if __name__ == "__main__":
    main()
