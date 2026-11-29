"""Smoke-test the active role guard on a compact, source-preserving WebshopXML upload."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
from xml.etree.ElementTree import Element, ElementTree, SubElement

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_preview_smoke import verify
from hill_model import assert_inputs
from hill_preview_supplier_uploads import BUN_UPLOAD
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products
from teacher import FOLDER, SOURCE_TASK, TASK, update_current


def article_group(groups, row):
    group = SubElement(groups, "ArticleGroup", id=row["source_group_sha256"][:24])
    SubElement(group, "Supplier", id=row["supplier_id"])
    attributes = []
    description = None
    specifications = None
    for segment in row["evidence"].split(" | "):
        key, separator, value = segment.partition(": ")
        if not separator:
            raise ValueError("The original article does not have named source fields")
        if key == "Description":
            description = value
        elif key in {"Name", "Brand", "Kind"}:
            SubElement(group, key).text = value
        elif re.fullmatch(r"Specification \d+", key):
            if specifications is None:
                specifications = SubElement(group, "Specifications")
            SubElement(SubElement(specifications, "Specification"), "Header").text = value
        else:
            attributes.append((key, value))
    headers = SubElement(group, "SupplierHeaders")
    for position, (name, _) in enumerate(attributes):
        SubElement(headers, "SupplierHeader", id=str(position), name=name)
    article = SubElement(SubElement(group, "Articles"), "Article")
    SubElement(article, "ArticleNumber").text = row["product_id"]
    if description:
        SubElement(article, "Description").text = description
    properties = SubElement(article, "SupplierProperties")
    for position, (_, value) in enumerate(attributes):
        SubElement(SubElement(properties, "SupplierProperty", header=str(position)), "Value").text = value


def input_fixture(path, articles):
    document = Element("Webshop", version="3.1", language="fr")
    groups = SubElement(document, "ArticleGroups")
    for row in articles:
        article_group(groups, row)
    ElementTree(document).write(path, encoding="utf-8", xml_declaration=True)
    normalized = list(iter_file_products(path, ".xml"))
    for given, received in zip(articles, normalized, strict=True):
        if (given["product_id"], given["supplier_id"], given["evidence"], given["language"]) != (
                received.product_id, received.supplier_id, received.evidence, received.language):
            raise ValueError(f"The compact XML changed original classifier evidence for {given['product_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    registered = {row["product_id"]: row for row in rows(config["panel"])}
    articles = [registered[identity] for identity in config["ids"]]
    path = FOLDER / f"{config['id']}-supplier-subset.xml"
    input_fixture(path, articles)
    env = {**os.environ, "AGENTTRAINED_BUNDLE": str(TASK / "deliverables/Cliscript"),
           "AGENTTRAINED_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("EZBASE_AGENT", None)
    launcher = SOURCE_TASK / "deliverables/Cliscript/classify"
    info = json.loads(subprocess.check_output([launcher, "--preview-info"], env=env, timeout=45))
    if info["confidenceProfile"] != config["profile_id"]:
        raise ValueError("The direct launcher loaded a different confidence profile")
    direct = json.loads(subprocess.check_output([launcher, "--input", path], env=env, timeout=100))
    for article, result in zip(articles, direct, strict=True):
        if result["ProductId"] != article["product_id"] or result["SupplierId"] != article["supplier_id"]:
            raise ValueError("The CLI changed a reviewed source article identity")
        exact = article["expected"]
        if exact:
            detail = verify(result, "classified")["EzBaseClassification"]
            if exact != "/".join(detail[f"Classification{level}Id"] for level in range(1, 5)):
                raise ValueError("The source control lost its verified exact catalog class")
        else:
            verify(result, "needs_review", "contradictory_product_context")
    bun = shutil.which("bun")
    if bun is None:
        raise FileNotFoundError("Bun is required to compare the standard WebTest upload handler")
    env.update(EZBASE_UPLOAD_SERVER=str(ROOT / config["server"]),
               EZBASE_UPLOAD_FIXTURES=json.dumps({"supplier": str(path)}))
    web = json.loads(subprocess.check_output([bun, "-e", BUN_UPLOAD], cwd=ROOT, env=env, timeout=150))
    if web["info"] != info or web["results"]["supplier"] != direct:
        raise ValueError("WebTest and the direct CLI returned different metadata or results")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "metadata": info, "results": direct, "matched_upload_rows": len(direct),
        "fixture": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
        "original_panel": config["panel"], "seconds": monotonic() - started,
    })
    update_current(phase="Verified live source-role decisions through the CLI and Bun upload handler",
                   hill_metrics={"matched CLI and WebTest rows": len(direct)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
