"""Compare options with original workbook evidence and corroborated supplier descriptions."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    matched = {row["change_locations"][0]: row for row in normalized_rows(config["sample"])}
    workbook = ROOT / config["workbook"]
    original = {row.location: row for row in records_for(workbook, {}) if row.location in matched}
    if len(matched) != config["sample"]["records"] or original.keys() != matched.keys():
        raise ValueError("The source workbook positions and corroborated identities differ")
    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    valid = set(catalog.leaves)
    counts, option_families = Counter(), Counter()

    def menu(evidence):
        row = {"evidence": evidence, "language": "de"}
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role,
                               product_fields)["fused_eight"]

    def comparisons():
        for location, joined in matched.items():
            if monotonic() >= stop:
                raise TimeoutError("The full assortment description comparison did not complete")
            source = original[location]
            if source.product_id != joined["product_id"] or joined["label_status"] != "unreviewed":
                raise ValueError("The verified source evidence belongs to a different article")
            raw = source.evidence
            added = " | ".join(field for field in joined["catalog_evidence"].split(" | ")
                               if field.startswith(("Name: ", "Description: ")))
            combined = " | ".join(filter(None, (added, raw)))
            before, after = menu(raw), menu(combined)
            if any(len(set(options)) != len(options) or set(options) - valid for options in (before, after)):
                raise ValueError("The comparison includes invalid catalog options")
            counts["matched product groups"] += 1
            counts["baseline menu offered"] += bool(before)
            counts["enriched menu offered"] += bool(after)
            counts["changed menu"] += before != after
            counts["changed first choice"] += before[:1] != after[:1]
            counts["disjoint options"] += bool(before and after and not set(before) & set(after))
            if after:
                option_families[after[0].rpartition("/")[0]] += 1
            identity = sha256(f"{config['inputs'][config['workbook']]}|{source.product_id}|{joined['gtin']}".encode()).hexdigest()
            yield {**joined, "id": f"assortment-pair-{identity[:20]}", "source_group_sha256": identity,
                   "evidence": raw, "challenger_evidence": combined, "language": "de",
                   "menu": before, "candidate_menu": after, "expected": None}
            if counts["matched product groups"] % 150 == 0:
                update_current(phase=f"Compared menus for {counts['matched product groups']:,} verified ABB articles",
                               hill_metrics=dict(counts), device="cpu")

    output = persist(FOLDER / f"{config['id']}-ungraded-pairs.jsonl.gz", comparisons())
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "source_pairs": config["sample"], "options": output,
                      "counts": counts, "top_enriched_option_families": option_families,
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Compared raw and enriched menus for {output['records']:,} ABB article groups",
                   hill_metrics=dict(counts), kept_families=len(option_families),
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
