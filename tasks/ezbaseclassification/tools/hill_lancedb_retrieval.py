"""Compare current, wide lexical, and Teacher-indexed LanceDB candidate coverage."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import ranked_union
from lancedb_catalog import CatalogSearch
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ReferenceClassifier, candidate_menus, evidence_terms, load_reference, menu_views, product_fields, terms,
)
from teacher import FOLDER, PROGRESS, update_current

WIDTH = 200


def open_catalog_search(config, classifier):
    descriptor = config["index"]
    if classifier.catalog.version != descriptor["catalog_version"]:
        raise ValueError("The LanceDB generation does not match the preview catalog")
    return CatalogSearch(ROOT / descriptor["path"], classifier.catalog.version, descriptor["snapshot_sha256"])


def lance_views(index, evidence, language):
    name, details, traits = product_fields(evidence)
    if not name and not details:
        details = " ".join(evidence_terms(evidence))
    kind = " ".join(part[6:126] for part in evidence.split(" | ") if part.startswith("Kind: "))
    return [(weight / len(ranks), ranking) for weight, text, family in (
        (1.5, name, False), (1.1, details, False),
        (1.1, " ".join((name, kind, traits)), True), (0.65, details, True),
    ) if (ranks := index.rank(text, language, WIDTH, family=family)) for ranking in ranks]


def candidate_sets(classifier, index, case):
    evidence, language = case["evidence"], case["language"]
    headers = menu_views(classifier.weighted, case, terms, evidence_terms)
    current = candidate_menus(case, headers, classifier.lexical, classifier.roles, product_fields)
    baseline = current["fused_eight"]
    existing_top = current["fused_twelve"]
    review = existing_top[:10]
    if "kruipolie" in evidence.casefold():
        why, paths = classifier.review_shortlist.proposals(evidence)
        if why == "penetrating oil with declared lubricant type":
            review = paths[:10]
    lexical = [path for path, _ in classifier.lexical.retrieve(evidence, WIDTH, language)]
    role = [path for path, _ in classifier.roles.rank(evidence, language)[:WIDTH]]
    legacy = [(1.4, existing_top), (1.05, lexical), (1.15, role)]
    new = lance_views(index, evidence, language)
    wide_legacy = ranked_union(legacy)
    wide_lance = ranked_union(new)
    fused = ranked_union([*legacy, *new])
    return {
        "baseline_8": baseline, "baseline_12": existing_top, "review_menu_10": review,
        "lancedb_8": wide_lance[:8], "lancedb_12": wide_lance[:12], "lancedb_200": wide_lance[:WIDTH],
        "legacy_200": list(dict.fromkeys([*baseline, *wide_legacy]))[:WIDTH],
        "hybrid_8": fused[:8], "hybrid_12": fused[:12], "hybrid_32": fused[:32],
        "hybrid_200": list(dict.fromkeys([*baseline, *fused]))[:WIDTH],
    }


def recall(records):
    metrics = defaultdict(Counter)
    groups = defaultdict(Counter)
    for row in records:
        expected = row["expected"]
        baseline = row["menus"]["baseline_8"]
        for arm, menu in row["menus"].items():
            metrics[arm].update({"cases": 1, "candidates": len(menu), "full_200": len(menu) == WIDTH})
            if expected:
                present = expected in menu
                metrics[arm].update({"eligible": 1, "found": present, "rank_one": bool(menu) and menu[0] == expected,
                                     "gained": present and expected not in baseline,
                                     "lost": not present and expected in baseline})
                groups[(arm, row["group"])].update({"cases": 1, "found": present})
    for (arm, _), group in groups.items():
        metrics[arm].update({"group_count": 1, "group_weighted_found": group["found"] / group["cases"]})
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.base_reference != progress["model"]:
        raise ValueError("Expected the approved model reference")
    index = open_catalog_search(config, classifier)
    allowed = set(classifier.catalog.leaves)
    records = []
    report = {}
    for name, descriptor in config["panels"].items():
        cases = rows(descriptor)
        if limit := descriptor.get("limit"):
            cases = diversity_order(cases, limit, config["seed"])
        cohort = []
        for case in cases:
            if monotonic() >= stop:
                break
            menus = candidate_sets(classifier, index, case)
            if any(set(menu) - allowed or len(set(menu)) != len(menu) for menu in menus.values()):
                raise ValueError("Invalid or duplicated level-4 catalog routes")
            measured = {**case, "cohort": name, "menus": menus}
            cohort.append(measured)
            records.append(measured)
            if len(records) % 40 == 0:
                update_current(phase=f"Compared retrieval for {len(records)} paired examples", device="cpu",
                               hill_metrics={"paired cases": len(records)})
        report[name] = {"target": len(cases), "cases": len(cohort), "groups": len({row["group"] for row in cohort}),
                        "families": len({row["expected"].rpartition("/")[0] for row in cohort if row["expected"]}),
                        "languages": Counter(row["language"] for row in cohort),
                        "formats": Counter(row["format"] for row in cohort), "arms": recall(cohort)}
        if len(cohort) != len(cases):
            break
    seconds = monotonic() - started
    receipt = FOLDER / f"{config['id']}.json"
    trace = persist(FOLDER / f"{config['id']}.jsonl.gz", records)
    write_json(receipt, {"cohorts": report, "trace": trace, "seconds": seconds})
    update_current(phase=f"Measured candidate recall for {len(records)} frozen paired cases", device="cpu",
                   hill_metrics={"paired cases": len(records), "pairs per minute": len(records) * 60 / seconds},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})
    if not records:
        raise TimeoutError("No paired candidate coverage completed")


if __name__ == "__main__":
    main()
