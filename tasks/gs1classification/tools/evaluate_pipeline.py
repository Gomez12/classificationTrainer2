"""Evaluate the experimental file-to-JSONL pipeline on independently authored synthetic products."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace
from xml.etree import ElementTree as XML
from zipfile import ZipFile, ZipInfo

from catalog import TASK

sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from infer import Engine, result
from supplier_sources import source_rows


def create_fixture(cases, path):
    """Build multilingual Webshop payloads using original source record boundaries."""
    by_locale = {locale: XML.Element("Webshop", {"version": "3.1", "language": locale})
                 for locale in {case["locale"] for case in cases}}
    for case in cases:
        code = case["id"]
        root = by_locale[case["locale"]]
        group = XML.SubElement(root, "ArticleGroup", id=code)
        XML.SubElement(group, "Supplier", name="Synthetic test supplier")
        articles = XML.SubElement(group, "Articles")
        article = XML.SubElement(articles, "Article", id=code)
        XML.SubElement(article, "ArticleNumber").text = code
        XML.SubElement(article, "Description").text = case["evidence"]
        if code == "p01":
            XML.SubElement(article, "ArticleGtin").text = "00012345600012"
        if properties := case.get("properties"):
            source_fields = XML.SubElement(article, "SupplierProperties")
            for position, field in enumerate(properties, 1):
                key = str(position)
                header = XML.SubElement(group, "ArticleTableHeader", headerId=key)
                XML.SubElement(header, "Name").text = field["name"]
                prop = XML.SubElement(source_fields, "Property", header=key, unit=field["unit"])
                XML.SubElement(prop, "Value").text = field["value"]
    with ZipFile(path, "w") as archive:
        for locale, root in sorted(by_locale.items()):
            member = ZipInfo(f"products-{locale}.xml")
            archive.writestr(member, XML.tostring(root, encoding="utf-8"))


def evaluate(engine, cases, file):
    args = SimpleNamespace(requirements_profile=None, target_market=None, same_packaging=False)
    counts = Counter(brick_correct=0, eligible_bricks=0, abstained=0,
                     attributes_expected=0, attributes_emitted=0, attributes_correct=0,
                     conditional_attributes_expected=0, conditional_attributes_emitted=0,
                     conditional_attributes_correct=0, conditional_quantity_expected=0,
                     conditional_quantity_emitted=0, conditional_quantity_correct=0,
                     quantities_expected=0, quantities_emitted=0, quantities_correct=0)
    outputs = []
    started = monotonic()
    for row in source_rows(file):
        expected = cases[row["product_id"]]
        actual = result(engine, row, args)
        want = expected["brick"]
        prediction = actual["brick_code"] or "abstain"
        counts["eligible_bricks"] += want != "abstain"
        counts["brick_correct"] += want == prediction != "abstain"
        counts["abstained"] += prediction == "abstain"
        counts["correctly_abstained"] += prediction == want == "abstain"
        wanted_attributes = set(expected.get("attributes", {}).items())
        got_attributes = {(a["attribute_code"], a["value_code"]) for a in actual["brick_attributes"]}
        counts["attributes_expected"] += len(wanted_attributes)
        counts["attributes_emitted"] += len(got_attributes)
        if want == prediction != "abstain":
            counts["attributes_correct"] += len(wanted_attributes & got_attributes)
            counts["conditional_attributes_expected"] += len(wanted_attributes)
            counts["conditional_attributes_emitted"] += len(got_attributes)
            counts["conditional_attributes_correct"] += len(wanted_attributes & got_attributes)
        wanted_quantities = {key: tuple(value) for key, value in expected.get("quantities", {}).items()}
        got_quantities = {f["bms_id"]: (f["value"], f["unit_code"]) for f in actual["trade_item_fields"]
                          if f["bms_id"] in {"3733", "3777"}}
        counts["quantities_expected"] += len(wanted_quantities)
        counts["quantities_emitted"] += len(got_quantities)
        correct_quantities = sum(wanted_quantities.get(key) == value for key, value in got_quantities.items())
        counts["quantities_correct"] += correct_quantities
        if want == prediction != "abstain":
            counts["conditional_quantity_expected"] += len(wanted_quantities)
            counts["conditional_quantity_emitted"] += len(got_quantities)
            counts["conditional_quantity_correct"] += correct_quantities
        outputs.append({"expected": expected, "result": actual})
    if len(outputs) != len(cases):
        raise ValueError("Input review fixture did not produce each expected case")
    if {row["result"]["product_id"] for row in outputs} != set(cases):
        raise ValueError("Input review fixture duplicated or omitted product IDs")
    return {"n": len(outputs), **dict(counts), "seconds": monotonic() - started, "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-verifier", action="store_true")
    parser.add_argument("--manifest", type=Path, default=TASK / "deliverables/agenttrained/manifest.json")
    parser.add_argument("--cases", type=Path, default=TASK / "datasets/checkdata/goldensynthetic/end-to-end-v1.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(TASK / "assets/sessions"):
        parser.error("Choose an output location inside the task session directory")
    output.mkdir(parents=True, exist_ok=True)
    config_path = TASK / args.manifest
    config = json.loads(config_path.read_text())
    source = TASK / args.cases
    cases = json.loads(source.read_text())
    path = output / "fixture.zip"
    create_fixture(cases, path)
    if args.base_verifier:
        config.pop("reranker_adapter", None)
    engine = Engine(config, with_enrichment=True, requirements_profile=None)
    receipt = evaluate(engine, {case["id"]: case for case in cases}, path)
    with source.open("rb") as stream:
        receipt["dataset_sha256"] = file_digest(stream, "sha256").hexdigest()
    with config_path.open("rb") as stream:
        receipt["manifest_sha256"] = file_digest(stream, "sha256").hexdigest()
    (output / "results.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "outputs"}, indent=2))


if __name__ == "__main__":
    main()
