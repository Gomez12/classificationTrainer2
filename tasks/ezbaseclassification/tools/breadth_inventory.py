"""Audit all reserved supplier groups and probe the current readers on every raw source."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from itertools import islice
from pathlib import Path
import re
import sys
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, SOURCE_TASK, update_current

FIELDS = re.compile(r"(?:^| \| )([^:|]{1,65}): ")
SHAPE = {
    "description", "article name", "articlename", "name", "productname", "productnaam", "description1",
    "title", "kind", "type", "brand", "merk", "specification", "specificationheader", "specificationfooter",
    "omschrijving", "bezeichnung", "désignation", "montage", "installation", "power source", "material",
    "materiaal", "matière", "werkstoff", "standard", "afwerking", "finish",
}


def profile_text(evidence):
    labels = tuple(match.group(1).strip().casefold() for match in FIELDS.finditer(evidence))
    narrow = [label if label in SHAPE else "numbered specification" if re.fullmatch(r"specification \d+", label)
              else "other property" for label in labels]
    length = len(evidence)
    span = "empty" if not length else "1–79" if length < 80 else "80–249" if length < 250 else "250–999" if length < 1000 else "1000+"
    return narrow, span


def audit_pools(config, current):
    imported = {}
    profiles = defaultdict(lambda: defaultdict(Counter))
    groups = {}
    unique_evidence = {}
    counts = Counter()
    languages = defaultdict(Counter)
    last = perf_counter()
    for reference in config["pools"]:
        path = ROOT / reference["path"]
        if digest(path) != reference["sha256"]:
            raise ValueError("A source-pool manifest has changed")
        document = read_json(path)
        for source, row in document["source_inventory"].items():
            if row["sha256"] != current[f"DirtyInputData/{source}"]:
                raise ValueError("The source pools were made from a different article snapshot")
        imported[document["id"]] = {}
        for split in ("training_pool", "evaluation_holdout"):
            pool = document["pools"][split]
            source = (ROOT / document["storage"] / pool["path"]).resolve()
            if not source.is_relative_to(ROOT / ".artifacts/source-pools") or digest(source) != pool["sha256"]:
                raise ValueError("A source pool is missing or changed")
            content = sha256()
            records = 0
            with gzip.open(source, "rb") as archive:
                for line in archive:
                    content.update(line)
                    row = json.loads(line)
                    if row["label_status"] != "unreviewed" or row["group_key"] in groups:
                        raise ValueError("A registered group is labeled or repeated across source pools")
                    groups[row["group_key"]] = split
                    article = row["article"]
                    evidence = article["evidence"]
                    identity = sha256(evidence.casefold().encode()).digest()
                    if evidence and unique_evidence.setdefault(identity, split) != split:
                        counts["cross_split_exact_evidence_matches"] += 1
                    info = profiles[row["source_file"]]
                    info["records"][split] += 1
                    info["quality"]["product_id"] += bool(article["product_id"])
                    info["quality"]["supplier_id"] += bool(article["supplier_id"])
                    info["quality"]["errors"] += bool(article["reason"])
                    info["languages"][article["language"]] += 1
                    languages[split][article["language"]] += 1
                    fields, span = profile_text(evidence)
                    info["evidence_length"][span] += 1
                    info["field_count"][min(len(fields), 16)] += 1
                    info["fields"].update(set(fields))
                    info["lead_shapes"][" | ".join(fields[:3]) or "unlabeled text"] += 1
                    records += 1
                    counts[split] += 1
                    if perf_counter() - last > 15:
                        last = perf_counter()
                        update_current(phase=f"Audited {sum(counts[part] for part in ('training_pool','evaluation_holdout')):,} source groups",
                                       breadth_profile=dict(counts))
            if records != pool["groups"] or content.hexdigest() != pool["payload_sha256"]:
                raise ValueError("A pool record ledger does not match its original manifest")
            imported[document["id"]][split] = {"records": records, "sha256": pool["sha256"]}
    for info in profiles.values():
        info["lead_shapes"] = dict(info["lead_shapes"].most_common(12))
    return {"counts": counts, "profiles": profiles, "languages": languages, "origins": imported}


def probe_inputs(config, current):
    sys.path.insert(0, str(RELEASE))
    from runtime.supplier_input import iter_file_products

    probes = {}
    for name, profile in current["source_profile"].items():
        path = INPUT / name
        if digest(path) != profile["sha256"]:
            raise ValueError(f"Source changed before fresh parser probe: {name}")
        count = (profile["articles"] if profile["articles"] <= config["full_export_threshold"] else config["probe_articles"])
        started = perf_counter()
        articles = iter_file_products(path, path.suffix.lower())
        measures = Counter()
        languages, fields, locations = Counter(), Counter(), set()
        try:
            for product in islice(articles, count):
                measures["articles"] += 1
                measures["identified"] += bool(product.product_id)
                measures["errors"] += bool(product.reason)
                measures["duplicated_locator"] += product.location in locations
                locations.add(product.location)
                languages[product.language] += 1
                fields.update(set(profile_text(product.evidence)[0]))
        finally:
            articles.close()
        probes[name] = {**measures, "target": count, "source_articles": profile["articles"],
                        "format": profile["format"], "languages": languages, "fields": fields,
                        "seconds": perf_counter() - started}
        update_current(phase=f"Verified source ingestion on {len(probes)} of {len(current['source_profile'])} exports")
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    update_current(phase="Scanning training-only and protected supplier groups")
    profile = audit_pools(config, progress["input_fingerprints"])
    probes = probe_inputs(config, progress)
    output = FOLDER / "breadth-inventory.json"
    write_json(output, {**profile, "fresh_ingestion": probes, "input_fingerprints": progress["input_fingerprints"],
                        "profile_kind": "first bounded raw probes and complete normalized pool scan"})
    update_current(breadth_profile={**profile["counts"], "source count in group pools": len(profile["profiles"]),
                                   "fresh source exports exercised": len(probes),
                                   "fresh source articles": sum(case["articles"] for case in probes.values()),
                                   "fresh source articles with IDs": sum(case["identified"] for case in probes.values())},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   phase="Full audited pool inventory and source reader probes saved", device="cpu")


if __name__ == "__main__":
    main()
