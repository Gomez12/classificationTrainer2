"""Freeze a product-group-disjoint panel from existing reviewed supplier evidence."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path

from development_scale import persist
from framework.methodology.state import read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_model import assert_inputs
from training_evidence_identity import training_evidence_key


EXACT_KINDS = {"exact", "verified_exact", "role_boundary_exact"}
REVIEW_KINDS = {"review", "verified_review"}


def identities(row):
    yield "group", row["group"]
    yield "evidence", training_evidence_key(row)
    if source := row.get("source_group_sha256"):
        yield "source group", source
    if expected := row["expected"]:
        yield "catalog family", expected.rpartition("/")[0]
    if product := row.get("source_product_id") or row.get("product_id"):
        yield "product", f"{row.get('source')}|{product}"


def order(cases, seed):
    return sorted(cases, key=lambda row: sha256(f"{seed}|{row['id']}".encode()).digest())


def stratify(cases, seed):
    lanes = defaultdict(deque)
    for row in order(cases, seed):
        lanes[row["format"], row["fixture_language"]].append(row)
    while lanes:
        for key in list(lanes):
            yield lanes[key].popleft()
            if not lanes[key]:
                del lanes[key]


def split(cases, seed):
    partitions = defaultdict(list)
    groups = defaultdict(list)
    for case in cases:
        groups[bool(case["expected"]), case["format"], case["fixture_language"]].append(case)
    for stratum, subset in groups.items():
        offset = sha256(f"{seed}|{stratum}".encode()).digest()[0] % 3
        for position, row in enumerate(order(subset, seed)):
            partitions["confirmation" if (position + offset) % 3 == 2 else "development"].append(row)
    return {name: list(stratify(data, seed)) for name, data in partitions.items()}


def describe(data):
    return {
        "articles": len(data),
        "exact": sum(bool(row["expected"]) for row in data),
        "review_controls": sum(not row["expected"] for row in data),
        "sources": dict(Counter(row["source"] for row in data)),
        "formats": dict(Counter(row["format"] for row in data)),
        "languages": dict(Counter(row["fixture_language"] for row in data)),
    }


def freeze(config, output):
    assert_inputs(config)
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The reviewed supplier panel uses a different preview")
    required = ("id", "group", "expected", "language", "fixture_language", "format", "kind", "evidence")
    allowed = set(catalog.leaves)
    occupied, seen, pool, cached = set(), set(), [], {}
    rejected = Counter()
    seen_sources = Counter()
    for item in config["sources"]:
        source = rows(item["panel"])
        baseline = {row["id"]: row[item["trace_field"]] for row in rows(item["trace"])} if "trace" in item else {}
        for row in source:
            if any(key not in row for key in required) or row.get("reason") or not row["evidence"].strip():
                rejected["missing original evidence fields or input error"] += 1
                continue
            expected = row["expected"]
            if expected and (expected not in allowed or row["kind"] not in EXACT_KINDS):
                rejected["unverified exact catalog label"] += 1
                continue
            if not expected and row["kind"] not in REVIEW_KINDS:
                rejected["partial negative constraint"] += 1
                continue
            keys = set(identities(row))
            if occupied & keys or row["id"] in seen:
                rejected["duplicate family or source identity"] += 1
                continue
            carried = {**row, "source": row.get("source") or row.get("file") or item["name"]}
            if observed := baseline.get(row["id"]):
                if any(observed[key] != row[key] for key in required if key != "evidence"):
                    raise ValueError(f"Cached supplier decision does not match {row['id']}")
                cached[row["id"]] = observed
            pool.append(carried)
            occupied.update(keys)
            seen.add(row["id"])
            seen_sources[item["name"]] += 1
    partitions = split(pool, config["seed"])
    if not all(name in partitions for name in ("development", "confirmation")):
        raise ValueError("Need two distinct source partitions")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, data in partitions.items():
        eligible_cache = [cached[row["id"]] for row in data if row["id"] in cached]
        parent = output.with_name(f"{output.stem}-{name}")
        report[name] = {
            **describe(data),
            "panel": persist(parent.with_suffix(".jsonl.gz"), data),
            "score_cache": persist(parent.with_name(f"{parent.name}-cached.jsonl.gz"), eligible_cache),
            "previously_scored": len(eligible_cache),
        }
    write_json(output, {"catalog": catalog.version, "groups": len({row["group"] for row in pool}), "cases": len(pool),
                        "provenance": dict(seen_sources), "excluded": dict(rejected), "partitions": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(read_json(args.config), args.output.resolve())


if __name__ == "__main__":
    main()
