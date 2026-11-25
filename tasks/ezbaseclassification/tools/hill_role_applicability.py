"""Measure actual supplier coverage of the catalog-grounded title role guard."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import complete_small_sources, pool_records
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_native_role_inventory import assess
from hill_panels import menu_views
from hill_title_role_filter import TitleReferenceFilter
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import named_fields, normalized_name
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    transform = TitleReferenceFilter(catalog, named_fields, normalized_name)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    counts = defaultdict(Counter)
    seen, examples = set(), []
    last_report = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, product in stream:
            if monotonic() >= stop:
                raise TimeoutError("The fingerprinted group sample was not fully inspected")
            key = source, group
            if key in seen:
                raise ValueError("The supplier scope contains a repeated group")
            seen.add(key)
            bucket = counts[source]
            bucket["groups"] += 1
            if product["reason"] or not product["product_id"]:
                bucket["invalid_input"] += 1
                continue
            evidence = product["evidence"]
            signals = assess(evidence)
            bucket.update(signals)
            if "explicit_reference_only" in signals:
                row = {"evidence": evidence, "language": product["language"]}
                views = menu_views(index, row, terms, evidence_terms)
                menu = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
                cleaned = transform(evidence, menu)
                if cleaned != evidence:
                    bucket["title_reference_guard"] += 1
                    key_hash = sha256(f"{source}|{group}".encode()).hexdigest()
                    examples.append({"source": source, "group_sha256": key_hash,
                                     "language": product["language"], "evidence": evidence,
                                     "transformed": cleaned, "menu": menu})
            if monotonic() - last_report > 25:
                last_report = monotonic()
                update_current(phase=f"Checked product-role coverage on {len(seen):,} supplier groups",
                               hill_metrics={"supplier groups inspected": len(seen)}, device="cpu")
    total = Counter()
    for source in counts.values():
        total.update(source)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"counts": total, "sources": counts, "examples": examples,
                        "seconds": monotonic() - started, "label_status": "unreviewed applicability"})
    update_current(phase=f"Verified title-reference applicability on {len(seen):,} unique supplier groups",
                   hill_metrics={"supplier groups": len(seen), "title guard activations": total["title_reference_guard"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
