"""Compare catalog compound search and a reserved incumbent pool on frozen inputs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_lancedb_retrieval import WIDTH, candidate_sets, recall
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import ranked_union
from lancedb_catalog import CatalogSearch
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ReferenceClassifier, DESCRIPTION_FIELDS, TITLE_FIELDS, load_reference, product_fields, terms,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import sold_item_projection
from teacher import FOLDER, PROGRESS, STATE, index_catalogs, update_current

UNITS = {"kg", "cm", "mm", "ml", "inch", "volt", "watt", "bar", "grad"}
STANDARDS = {"din", "en", "iso", "ansi", "astm", "iec"}


def query_words(text):
    tokens = terms(text)
    return " ".join(dict.fromkeys(token for i, token in enumerate(tokens)
                                  if (token not in UNITS and any(map(str.isalpha, token)))
                                  or (i and tokens[i - 1] in STANDARDS)))


def query_views(index, evidence, language):
    _, projected, _, _ = sold_item_projection(evidence, TITLE_FIELDS, DESCRIPTION_FIELDS)
    name, details, traits = product_fields(projected)
    title = query_words(name)
    description = query_words(details)
    title_and_traits = query_words(f"{name} {traits}")
    result = []
    for weight, text, tag, mode in (
        (1.7, title, language, {}), (1.25, title, language, {"compounds": True}),
        (1.0, description, language, {}), (0.50, description, "und", {}),
        (0.85, title_and_traits, language, {"family": True}),
    ):
        rankings = [ranking for ranking in index.rank(text, tag, WIDTH, **mode) if ranking]
        for ranking in rankings:
            result.append((weight / len(rankings), ranking))
    return result


def refined_menus(index, case):
    menus = case["menus"]
    older = menus["legacy_200"]
    baseline = menus["baseline_8"]
    additional = ranked_union(query_views(index, case["evidence"], case["language"]))
    combined = ranked_union([(2.0, baseline), (1.0, older), (1.5, additional)])
    reserved = set(older[:128])
    fresh = [path for path in additional if path not in reserved]
    return {**menus, "word_and_compound_200": additional[:WIDTH],
            "reserved_compound_200": list(dict.fromkeys([*older[:128], *fresh[:48], *older[128:], *additional]))[:WIDTH],
            "refined_8": combined[:8],
            "guarded_compound_8": list(dict.fromkeys([*baseline[:4], *combined]))[:8],
            "guarded_compound_12": list(dict.fromkeys([*baseline, *additional[:16], *combined]))[:12]}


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
        raise ValueError("The compound search must use the pinned baseline")

    if refresh := config.get("refresh"):
        refresh_path = ROOT / refresh
        publisher = read_json(refresh_path)
        if publisher["snapshot_sha256"] != progress["catalog_refresh"]["snapshot_sha256"]:
            raise ValueError("The publisher source must match the verified session snapshot")
        generations = index_catalogs(read_json(STATE), refresh_path, publisher)
    else:
        generations = config["generations"]
    preview = generations["preview"]
    index = CatalogSearch(ROOT / preview["path"], classifier.catalog.version, preview["snapshot_sha256"])
    allowed = set(classifier.catalog.leaves)

    earlier = rows(config["earlier_candidates"]) if "earlier_candidates" in config else []
    partitions = {key: [case for case in earlier if case["cohort"] == key]
                  for key in dict.fromkeys(case["cohort"] for case in earlier)}
    if config.get("panels"):
        word = config["word_index"]
        word_index = CatalogSearch(ROOT / word["path"], classifier.catalog.version, word["snapshot_sha256"])
        inherited = rows(config["development_exclusions"])
        excluded = {case["group"] for case in inherited} | {case["expected"].rpartition("/")[0]
                                                           for case in inherited if case["expected"]}
        for cohort, descriptor in config["panels"].items():
            selected = rows(descriptor)
            if limit := descriptor.get("limit"):
                selected = diversity_order(selected, limit, config["seed"], excluded)
            partitions[cohort] = [{**case, "cohort": cohort} for case in selected]
    measured = defaultdict(list)
    count = 0
    for name, cases in partitions.items():
        for case in cases:
            if monotonic() >= stop:
                break
            if "menus" not in case:
                case["menus"] = candidate_sets(classifier, word_index, case)
            menus = refined_menus(index, case)
            if any(set(menu) - allowed or len(set(menu)) != len(menu) for menu in menus.values()):
                raise ValueError("Invalid or duplicated level-4 catalog routes")
            measured[name].append({**case, "menus": menus})
            count += 1
            if count % 50 == 0:
                update_current(phase=f"Compared improved candidate retrieval on {count} matched products", device="cpu",
                               hill_metrics={"paired cases": count})
        if len(measured[name]) != len(cases):
            break
    if not count:
        raise TimeoutError("No paired compound search coverage completed")
    trace = persist(FOLDER / f"{config['id']}.jsonl.gz", (row for panel in measured.values() for row in panel))
    cohorts = {name: {"target": len(partitions[name]), "cases": len(panel), "arms": recall(panel),
                      "groups": len({row["group"] for row in panel}), "languages": Counter(row["language"] for row in panel),
                      "formats": Counter(row["format"] for row in panel),
                      "families": len({row["expected"].rpartition("/")[0] for row in panel if row["expected"]})}
               for name, panel in measured.items()}
    seconds = monotonic() - started
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"generations": generations, "cohorts": cohorts, "trace": trace, "seconds": seconds})
    update_current(phase=f"Measured compound candidate search across {count} matched products", device="cpu",
                   lancedb_catalogs=generations, hill_metrics={"paired cases": count, "pairs per minute": 60 * count / seconds},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
