"""Reproduce the live review suggestions and inspect the candidate-retrieval boundary."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from defusedxml.ElementTree import parse

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ReferenceClassifier, candidate_menus, evidence_terms, iter_file_products, load_reference,
    menu_views, product_fields, terms,
)
from teacher import FOLDER, PROGRESS, update_current


def product_groups(path):
    return {
        article.findtext("ArticleNumber"): {
            "group": group.get("id"), "name": group.findtext("Name"),
            "annotation": [(item.get("id"), item.get("name")) for item in group.findall("./Classifications/Classification")],
        }
        for group in parse(path).getroot().findall(".//ArticleGroups/ArticleGroup")
        for article in group.findall("./Articles/Article")
    }


def menu(classifier, evidence, language):
    row = {"evidence": evidence, "language": language}
    views = menu_views(classifier.weighted, row, terms, evidence_terms)
    return candidate_menus(row, views, classifier.lexical, classifier.roles, product_fields)["fused_twelve"][:10]


def suggestions(result):
    return [
        {"path": "/".join(option["EzBaseClassification"][f"Classification{depth}Id"] for depth in range(1, 5)),
         "label": option["EzBaseClassification"]["Classification4Description"], "score": option["Confidence"]}
        for item in result.get("ClassificationPossibilties", ())
        for option in (item["Classification"],)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    start = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(start, config, progress, reserve=20)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.catalog.version != config["catalog"] or classifier.base_reference != progress["model"]:
        raise ValueError("The audit must use the pinned preview")
    source = ROOT / config["source"]
    groups = product_groups(source)
    products = list(iter_file_products(source, source.suffix))
    if {product.product_id for product in products} != groups.keys():
        raise ValueError("The parsed articles differ from their source identifiers")
    products.sort(key=lambda product: product.product_id != config["anchor"])
    records = []
    for product in products:
        if monotonic() >= stop:
            break
        fields = dict(part.split(": ", 1) for part in product.evidence.split(" | ") if ": " in part)
        compact = " | ".join(f"{key}: {fields[key]}" for key in ("Name", "Description") if key in fields)
        typed = " | ".join(part for part in (compact, f"Name: {fields['Kind']}" if fields.get("Kind") else "") if part)
        result = classifier.classify(product)
        records.append({
            "id": product.product_id, **groups[product.product_id],
            "evidence": product.evidence, "language": product.language,
            "status": result["Classification"][0]["Status"], "reason": result["Classification"][0]["Reason"],
            "suggestions": suggestions(result),
            "candidate_paths": {
                "original": menu(classifier, product.evidence, product.language),
                "original_declared_language": menu(classifier, product.evidence, config["declared_language"]),
                "compact": menu(classifier, compact, product.language),
                "compact_with_type": menu(classifier, typed, config["declared_language"]),
            },
        })
        if len(records) % 8 == 0:
            update_current(phase=f"Audited {len(records)} actual supplier articles", device="cpu",
                           hill_metrics={"measured articles": len(records)})
    if not records:
        raise TimeoutError("No supplier output was captured")
    seconds = monotonic() - start
    result = {"catalog": classifier.catalog.version, "backend": "cpu", "source_articles": len(products),
              "source_groups": len({entry["group"] for entry in groups.values()}),
              "measured_groups": len({entry["group"] for entry in records}), "records": records,
              "statuses": Counter(entry["status"] for entry in records),
              "review_reasons": Counter(entry["reason"]["Code"] for entry in records if entry["reason"]),
              "seconds": seconds, "articles_per_minute": len(records) * 60 / seconds}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, result)
    update_current(phase=f"Compared published suggestions and retrieval views on {len(records)} original WD-40 articles",
                   device="cpu", hill_metrics={"measured articles": len(records), "groups": result["measured_groups"],
                                               "articles per minute": result["articles_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
