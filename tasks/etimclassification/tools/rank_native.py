"""Select explicitly described DirtyInput product types for compact class training."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
import re

from runtime.decisions import ClassSearch, compact
from runtime.infer import source_records
from tools.prepare_cases import ARTIFACTS, read_rows, write_rows
from tools.rank_curriculum import training_menus
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def catalogue_rows(config, catalog, excluded):
    rules_path = config["rules"]["path"]
    if checksum(rules_path) != config["rules"]["sha256"]:
        raise ValueError("The source-specific label rules changed")
    rule_sets = defaultdict(list)
    with open(rules_path, newline="", encoding="utf-8") as stream:
        for rule in csv.DictReader(stream, delimiter="\t"):
            code = rule["class_id"]
            if code not in catalog["Class"]:
                raise ValueError(f"Invalid label rule: {code}")
            if code not in excluded:
                rule_sets[rule["source"]].append((code, re.compile(rule["title"], re.I),
                                                 re.compile(rule["evidence"], re.I), rule["rationale"]))
    protected = read_rows("supplier.jsonl")
    gtins = {row["gtin"] for row in protected if row["gtin"]}
    ids = {compact(row["product_id"]) for row in protected if row["product_id"]}
    for name, spec in config["inputs"].items():
        path = Path(spec["path"])
        if not path.is_relative_to("input/DirtyInputData") or checksum(path) != spec["sha256"]:
            raise ValueError("A selected native training source changed")
        with_source = rule_sets[name]
        seen = set()
        for row in source_records(path):
            product_id = row.get("product_id")
            if not product_id or compact(product_id) in ids or row.get("gtin") in gtins:
                continue
            locale, text = max(row["evidence"].items(), key=lambda item: len(item[1]), default=("", ""))
            title, _, body = text.partition(" | ")
            hits = [(code, rationale) for code, matcher, corroborator, rationale in with_source
                    if matcher.search(title) and corroborator.search(body)]
            if len(hits) != 1:
                continue
            code, rationale = hits[0]
            # Group product variants by wording and the supplier's model series.
            title = title.removesuffix(" - " + product_id)
            stem = re.sub(r"(?:\d[\d.,/×-]*|\b[a-z]{1,4}\d+[a-z0-9-]*\b)", " ", title.casefold())
            series = re.match(r"([a-z]+[\d]{0,2})", product_id, re.I)
            identity = name, code, compact(stem), series.group(1).casefold() if series else ""
            if identity in seen:
                continue
            seen.add(identity)
            group = "dirty-native:" + sha256(repr(identity).encode("utf-8")).hexdigest()[:20]
            identifier = sha256(f"{name}:{product_id}".encode("utf-8")).hexdigest()[:20]
            yield {"id": identifier, "group_id": group, "version": config["version"], "class_id": code,
                   "catalog_group": catalog["Class"][code]["group"], "locale": locale,
                   "source": "Teacher-labelled DirtyInput product", "evidence": text[:720],
                   "rationale": rationale, "source_file": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalog = read_json(ARTIFACTS / "catalogs.json")[config["version"]]
    catalogs = {config["version"]: catalog}
    excluded = {row["class_id"] for row in checked_rows(config["authored"])}
    buckets = defaultdict(list)
    for row in catalogue_rows(config, catalog, excluded):
        buckets[row["class_id"]].append(row)
    selected = []
    for code, bucket in sorted(buckets.items()):
        selected.extend(rng.sample(bucket, min(len(bucket), config["per_class"])))
    search = ClassSearch(catalogs, [])
    peers = {config["version"]: defaultdict(list)}
    for code, entry in catalog["Class"].items():
        peers[config["version"]][entry["group"]].append(code)
    decisions = []
    for row in selected:
        row["source_menu"] = search.lookup(row["version"], row["evidence"], limit=64)
        alternatives = list(training_menus(row, catalogs, peers, 32, rng))
        decisions.extend(alternatives if rng.random() < .45 else alternatives[:2])
    previous = checked_rows(config["retention"])
    combined = decisions + previous
    rng.shuffle(combined)
    destination = config["id"] + ".jsonl"
    write_rows(destination, combined)
    result = {"decisions": len(combined), "native_products": len(selected), "native_decisions": len(decisions),
              "native_classes": len({row["class_id"] for row in selected}),
              "native_groups": len({row["catalog_group"] for row in selected}),
              "source_counts": Counter(row["source_file"] for row in selected),
              "per_class": Counter(row["class_id"] for row in selected),
              "sha256": checksum(ARTIFACTS / destination)}
    save_json(ARTIFACTS / f'{config["id"]}-summary.json', result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
