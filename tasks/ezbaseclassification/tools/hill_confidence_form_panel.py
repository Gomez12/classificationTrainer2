"""Freeze classification evidence in the exact JSON shape sent by the single-item form."""

import argparse
from collections import Counter
from pathlib import Path
import json
import sys
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current


def evidence_text(evidence):
    parts = []
    for segment in evidence.split(" | "):
        key, separator, value = segment.partition(": ")
        if separator and key.casefold() in {"name", "articlename", "description", "omschrijving", "beschrijving"}:
            parts.append(value)
        else:
            parts.append(segment)
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.ingest import safe_parse
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    groups, cases, inputs, by_origin = set(), [], [], Counter()
    for cohort, specification in config["cohorts"].items():
        candidates = sorted(rows(specification["panel"]), key=lambda row: order(config["seed"], row["id"]))
        issued = []
        for row in candidates:
            group = row["group"]
            if group in groups or bool(row["expected"]) != specification["eligible"]:
                continue
            text = evidence_text(row["evidence"])
            record = {"ProductId": f"form-{row['id']}", "Description": text}
            body = json.dumps(record, ensure_ascii=False).encode()
            product, = safe_parse(body, "article.json", ".json")
            if product.reason or product.product_id != record["ProductId"] or not product.evidence:
                raise ValueError("The WebTest form JSON lost the product identity or text")
            article = {
                **row, "id": record["ProductId"], "source": "article.json",
                "location": product.location, "product_id": product.product_id, "supplier_id": product.supplier_id,
                "evidence": product.evidence, "language": product.language, "format": "webtest-form-json",
                "cohort": cohort, "original_id": row["id"],
            }
            views = menu_views(index, article, terms, evidence_terms)
            article["menu"] = candidate_menus(article, views, lexical, roles, product_fields)["fused_eight"]
            issued.append(article)
            inputs.append({"id": article["id"], **record})
            groups.add(group)
            if len(issued) == specification["count"]:
                break
        if len(issued) != specification["count"]:
            raise ValueError(f"Insufficient independent form cases in {cohort}")
        cases.extend(issued)
        by_origin[cohort] = len(issued)
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "scope": "protected single-article WebTest JSON form", "sources": by_origin,
        "panel": persist(output.with_suffix(".jsonl.gz"), cases),
        "input_json": persist(output.with_name(output.stem + "-form-inputs.jsonl.gz"), inputs),
        "groups": len(groups), "eligible": sum(bool(row["expected"]) for row in cases),
        "exact_offered": sum(row["expected"] in row["menu"] for row in cases),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Froze independently labeled articles in the actual WebTest text input shape",
                   hill_metrics={"single-item reference groups": len(groups), "exact options offered":
                                 report["exact_offered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
