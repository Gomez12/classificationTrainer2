"""Audit catalog anchors for product-role conflicts and prepare matched menu views."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import DESCRIPTION_FIELDS, TITLE_FIELDS
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


ROLE_PATTERNS = {
    "set or kit": re.compile(r"\b(?:sets?|kits?|setsamenstelling|ensemble|coffret|assortiment|sortiment|satz|jeu de)\b",
                            re.IGNORECASE),
    "accessory or part": re.compile(r"\b(?:toe?behoren|accessor(?:y|ies)|accessoires?|zubeh[öo]r|ersatzteil|"
                                  r"spare part|pi[èe]ce de rechange)\b", re.IGNORECASE),
}


def role_conflicts(row, descriptions):
    primary = []
    for part in row["evidence"].split(" | "):
        key, _, value = part.partition(": ")
        if key.casefold() in TITLE_FIELDS:
            primary.append(value)
        elif key.casefold() in DESCRIPTION_FIELDS:
            primary.append(value[:160])
    supplied = " / ".join(primary)
    return [reason for reason, rule in ROLE_PATTERNS.items()
            if rule.search(supplied) and not any(rule.search(label) for label in descriptions)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    source = list(normalized_rows(config["panel"]))
    source_counts = Counter()
    exclusions = Counter()
    examples = []
    qualified = []
    for row in source:
        conflicts = role_conflicts(row, catalog.nodes[row["expected"]].values())
        if conflicts:
            exclusions.update(conflicts)
            if len(examples) < 18:
                examples.append({"id": row["id"], "source": row["source"], "expected": row["expected"],
                                 "conflicts": conflicts})
            continue
        qualified.append(row)
        source_counts[row["source"]] += 1
    exact, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    metrics = defaultdict(Counter)
    valid = set(catalog.leaves)

    def records():
        for row in qualified:
            if monotonic() >= stop:
                raise TimeoutError("The independent menus did not finish freezing")
            original = menu_views(exact, row, terms, evidence_terms)
            menus = candidate_menus(row, original, lexical, roles, product_fields)
            reference = menus["reference_eight"]
            for name, menu in menus.items():
                if len(menu) != len(set(menu)) or set(menu) - valid:
                    raise ValueError("Invalid catalog menu in the independent native panel")
                record_measure(metrics[name], menu, reference, row["expected"])
            yield {"id": row["id"], "menus": menus}

    evidence = persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", qualified)
    menus = persist(FOLDER / f"{config['id']}-menus.jsonl.gz", records())
    report = {"input_groups": len(source), "qualified_groups": len(qualified), "excluded_groups": len(source)-len(qualified),
              "exclusions_by_reason": exclusions, "examples": examples, "sources": source_counts,
              "evidence": evidence, "menus": menus, "metrics": metrics, "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase=f"Qualified {len(qualified)} independent supplier examples and froze matched menus",
                   breadth_datasets={"qualified groups": len(qualified), "withheld ambiguous groups": len(source)-len(qualified)},
                   hill_metrics={name: values["exact_offered"] for name, values in metrics.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
