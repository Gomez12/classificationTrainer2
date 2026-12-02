"""Prepare narrow ETIM class choices from existing independent training groups."""

import argparse
from collections import Counter, defaultdict
from random import Random

from runtime.decisions import class_prompt
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, decision, write_rows
from tools.rank_lexicon import load
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def prepare(config, catalogs):
    rng = Random(config["seed"])
    display, _ = load(config["lexicon"], catalogs)
    known = {row["group_id"] for spec in config["excluded"] for row in checked_rows(spec)}
    source = checked_rows(config["training"])
    rng.shuffle(source)
    groups = {}
    for row in source:
        if row["source"] not in {"Teacher-labelled DirtyInput product", "IXF realistic listing synthetic"}:
            continue
        if row["group_id"] not in known:
            groups.setdefault(row["group_id"], row)
    families = defaultdict(list)
    for version, catalog in catalogs.items():
        for code, entry in catalog["Class"].items():
            families[version, entry["group"]].append(code)
    prepared = []
    for row in groups.values():
        version, code, locale = row["version"], row["class_id"], row["locale"]
        evidence = (row.get("evidence") or original_evidence(row))[:720]
        if not evidence:
            continue
        meta = {**row, "split": "train"}
        peers = [other for other in families[version, row["catalog_group"]] if other != code]
        candidates = [other for other in row.get("source_menu", row["options"]) if other != code]
        sample = rng.sample(peers, min(len(peers), 8))
        detailed = list(dict.fromkeys([*candidates[:5], *sample, *candidates[5:]]))
        if len(detailed) < 8:
            spare = list(catalogs[version]["Class"])
            detailed = list(dict.fromkeys([*detailed, *rng.sample(spare, 12)]))
            detailed = [other for other in detailed if other != code]
        for turn in range(2):
            include = turn == 0 or rng.random() >= .22
            hard = detailed[:4]
            rest = rng.sample(detailed[4:17], min(len(detailed[4:17]), 4))
            options = (hard + rest)[:8 - include]
            if include:
                options.append(code)
            rng.shuffle(options)
            prompt = class_prompt(display[version], version, evidence, options, locale.split("-")[0])
            prepared.append(decision(meta, prompt, code if include else None, options, "class", code if include else None))
    rng.shuffle(prepared)
    path = config["id"] + ".jsonl"
    write_rows(path, prepared)
    stats = {"path": path, "sha256": checksum(ARTIFACTS / path), "cases": len(prepared),
             "groups": len({r["group_id"] for r in prepared}),
             "families": len({r["catalog_group"] for r in prepared}),
             "locales": Counter(row["locale"] for row in prepared)}
    save_json(ARTIFACTS / (config["id"] + "-summary.json"), stats)
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    prepare(config, read_json(ARTIFACTS / "catalogs.json"))


if __name__ == "__main__":
    main()
