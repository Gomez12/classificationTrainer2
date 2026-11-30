"""Freeze independent source and catalog cases before comparing GGUF inference."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_broad_panel import drafts
from hill_confidence_fit import rows
from hill_confidence_measure import ScoreRecordingClassifier, load_reference
from hill_evaluate import verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import SOURCE_TASK
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    evidence_terms, iter_file_products, product_fields, terms,
)
from training_evidence_identity import training_evidence_key


def priority(seed, value):
    return sha256(f"{seed}|{value}".encode()).digest()


def identities(row):
    yield "article group", row["group"]
    if row["expected"]:
        yield "catalog family", row["expected"].rpartition("/")[0]
    if row.get("source_group_sha256"):
        yield "source group", row["source_group_sha256"]
    yield "evidence", training_evidence_key(row)


def describe(cases):
    return {
        "counts": dict(Counter(f"{r['cohort']} {'exact' if r['expected'] else 'review control'}" for r in cases)),
        "languages": dict(Counter(r["fixture_language"] for r in cases)),
        "formats": dict(Counter(r["format"] for r in cases)),
        "supplier_sources": dict(Counter(r["source"] for r in cases if r["cohort"] == "supplier")),
        "catalog_families": len({r["group"] for r in cases if r["group"].count("/") == 2}),
    }


def stratified(cases, seed):
    queues = defaultdict(deque)
    for row in sorted(cases, key=lambda r: priority(seed, r["id"])):
        kind = row["cohort"], bool(row["expected"])
        stratum = row["fixture_language"], row["format"]
        queues[kind, stratum].append(row)
    totals = Counter()
    strata = Counter()
    # Preserve both genuine cases and ambiguity controls while broadening.
    targets = {("supplier", True): 0.22, ("supplier", False): 0.12,
               ("synthetic", True): 0.50, ("synthetic", False): 0.16}
    while queues:
        key = min(queues, key=lambda pair: (
            totals[pair[0]] / targets[pair[0]], strata[pair[1]], priority(seed, repr(pair)),
        ))
        yield queues[key].popleft()
        totals[key[0]] += 1
        strata[key[1]] += 1
        if not queues[key]:
            del queues[key]


def freeze_pool(config, output):
    assert_inputs(config)
    _, recipe, catalog, checkpoint, _, profile = load_reference("cpu")
    if catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"] or (
        profile is None or profile.identifier != config["confidence_profile"]
    ):
        raise ValueError("The source pool requires the signed benchmark preview")
    previous = [row for descriptor in config["excluded_panels"] for row in rows(descriptor)]
    occupied = {key for row in previous for key in identities(row)}
    trained = {event["group"] for event in read_json(checkpoint / "training.json")["events"]}
    cases = []
    exclusions = Counter()

    def add(row, cohort):
        keys = set(identities(row))
        expected = row["expected"]
        if row["group"] in trained or (expected and expected.rpartition("/")[0] in trained):
            exclusions["fitted catalog family"] += 1
        elif keys & occupied:
            exclusions["previous or duplicate group"] += 1
        elif row.get("reason") or not terms(row["evidence"]):
            exclusions["input cannot reach model scoring"] += 1
        elif expected and expected not in catalog.leaves:
            exclusions["reference not in pinned catalog"] += 1
        else:
            occupied.update(keys)
            cases.append({**row, "cohort": cohort})

    for source in config["source_panels"]:
        for row in rows(source["panel"]):
            if source["cohort"] == "supplier" and row["kind"] not in ("exact", "verified_exact", "verified_review"):
                exclusions["supplier label outside exact or reviewed outcomes"] += 1
                continue
            add(row, source["cohort"])
    covered = trained | {row["group"] for row in previous + cases}
    covered.update(row["expected"].rpartition("/")[0] for row in previous + cases if row["expected"])
    protected = set(read_json(ROOT / config["protection_registry"])["family_ids"]) - covered
    authored = list(drafts(catalog, protected, config))
    rejected = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.append(str(SOURCE_TASK / "tools"))
    with TemporaryDirectory(dir=output.parent, prefix="gguf-confirmation-") as temporary:
        for _, row in parse_batch(authored, catalog, iter_file_products, Path(temporary), rejected):
            add(row, "synthetic")
    if rejected:
        raise ValueError(f"Protected fixtures lost their catalog evidence: {dict(rejected)}")
    verify_panel_exposure({r["id"]: r for r in cases}, checkpoint)
    schedule = list(stratified(cases, config["seed"]))
    if len({r["id"] for r in schedule}) != len(schedule):
        raise ValueError("The confirmation pool must have unique article IDs")
    write_json(output, {
        "catalog": catalog.version, "pool": persist(output.with_suffix(".jsonl.gz"), schedule),
        "authored": len(authored), "excluded": dict(exclusions), **describe(schedule),
    })


def freeze_block(config, output, offset, count):
    pool = read_json(ROOT / config["pool"])
    cases = rows(pool["pool"])
    reference = load_reference("cpu")
    if reference[2].version != config["catalog"] or pool["catalog"] != config["catalog"]:
        raise ValueError("The pool belongs to another catalog")
    classifier = ScoreRecordingClassifier(*reference, "cpu")
    selected = []
    skipped = []
    cursor = offset
    for row in cases[offset:]:
        cursor += 1
        views = menu_views(classifier.weighted, row, terms, evidence_terms)
        menu = candidate_menus(row, views, classifier.lexical, classifier.roles, product_fields)["fused_eight"]
        if menu:
            selected.append({**row, "menu": menu})
        else:
            skipped.append(row["id"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} of {count} requested cases had model options")
    write_json(output, {"panel": persist(output.with_suffix(".jsonl.gz"), selected),
                        "offset": offset, "next_offset": cursor, "no_options": skipped, **describe(selected)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--offset", type=int)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    output = args.output.resolve()
    if args.offset is None:
        freeze_pool(config, output)
    else:
        if args.offset < 0 or not args.count or args.count < 1:
            parser.error("A block requires a nonnegative offset and a positive case count")
        freeze_block(config, output, args.offset, args.count)


if __name__ == "__main__":
    main()
