"""Measure ungraded catalog choices with and without literal EPBD glossary text."""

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
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    valid, counts = set(catalog.leaves), Counter()
    rows = list(normalized_rows(config["sample"]))

    def menu(evidence):
        record = {"evidence": evidence, "language": "und"}
        return candidate_menus(record, menu_views(index, record, terms, evidence_terms),
                               lexical, role, product_fields)["fused_eight"]

    def comparisons():
        for row in rows:
            if monotonic() >= stop:
                break
            if row["label_status"] != "unreviewed" or row["expected"] is not None:
                raise ValueError("EPBD context sampling expects only unlabeled product evidence")
            base = f"Name: {row['product_name']} | Brand: {row['brand']}"
            glossary = row["external_context"].get(config["context_language"])
            alternative = f"{base} | Description: EPBD source group, {glossary}" if glossary else base
            original = menu(base)
            options = menu(alternative) if glossary else original
            if any(len(set(group)) != len(group) or set(group) - valid for group in (original, options)):
                raise ValueError("An option is repeated or missing from the current catalog")
            counts["paired"] += 1
            counts["with glossary text"] += bool(glossary)
            counts["options changed"] += original != options
            counts["top option changed"] += original[:1] != options[:1]
            counts["disjoint menus"] += bool(original and options and not set(original) & set(options))
            identity = sha256(f"{config['source_sha256']}|{row['product_id']}".encode()).hexdigest()
            yield {**row, "id": f"epbd-pair-{identity[:20]}", "source_group_sha256": identity,
                   "evidence": base, "challenger_evidence": alternative, "menu": original, "candidate_menu": options}

    output = persist(FOLDER / f"{config['id']}-ungraded-pairs.jsonl.gz", comparisons())
    if output["records"] != len(rows):
        raise TimeoutError("The paired options profile did not complete")
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "sample": config["sample"], "pairs": output,
                      "counts": counts, "training_eligible": False,
                      "scope": "Technical options availability without reference classifications",
                      "seconds": monotonic() - started})
    update_current(phase=f"Compared catalog options for {len(rows)} ungraded EPBD articles",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
