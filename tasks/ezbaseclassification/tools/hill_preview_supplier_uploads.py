"""Verify the existing CLI and WebTest on manufacturer file upload layouts."""

import argparse
from csv import writer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from xml.etree.ElementTree import Element, ElementTree, SubElement

from openpyxl import Workbook

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, SOURCE_TASK, TASK, update_current


DESCRIPTION = "Whiteboard, magnetisch oppervlak, 90 x 120 cm."
OFFICE_LEAF = "10838/10855/45770/45771"

BUN_UPLOAD = """
import {basename} from "node:path";
const server = await import(process.env.EZBASE_UPLOAD_SERVER);
const input = JSON.parse(process.env.EZBASE_UPLOAD_FIXTURES);
const info = await (await server.fetch(new Request("http://localhost:3939/api/agent"))).json();
const results = {};
for (const [key, filename] of Object.entries(input)) {
    const form = new FormData();
    form.set("file", Bun.file(filename), basename(filename));
    const response = await server.fetch(new Request("http://localhost:3939/api/classify", {
        method: "POST", body: form,
    }));
    if (!response.ok) throw new Error(key + ": " + await response.text());
    results[key] = await response.json();
}
console.log(JSON.stringify({info, results}));
"""


def fixtures(directory):
    directory.mkdir()
    bmecat = directory / "bmecat.xml"
    root = Element("BMECAT", version="2005")
    catalog = SubElement(SubElement(root, "HEADER"), "CATALOG")
    SubElement(catalog, "LANGUAGE").text = "dut"
    transaction = SubElement(root, "T_NEW_CATALOG")
    product = SubElement(transaction, "PRODUCT")
    SubElement(product, "SUPPLIER_PID").text = "BME-001"
    details = SubElement(product, "PRODUCT_DETAILS")
    SubElement(details, "DESCRIPTION_SHORT").text = "Whiteboard"
    SubElement(details, "DESCRIPTION_LONG").text = DESCRIPTION
    incomplete = SubElement(SubElement(transaction, "PRODUCT"), "PRODUCT_DETAILS")
    SubElement(incomplete, "DESCRIPTION_SHORT").text = "Missing product identifier"
    ElementTree(root).write(bmecat, encoding="utf-8", xml_declaration=True)

    csv = directory / "manufacturer.csv"
    with csv.open("w", encoding="cp1252", newline="") as stream:
        sheet = writer(stream, delimiter=";")
        sheet.writerow(("Artikelnummer", "Kurztext", "Langtext"))
        sheet.writerow(("CSV-001", "Whiteboard", DESCRIPTION + " Inclusief bevestiging à vier schroeven."))

    xlsx = directory / "manufacturer.xlsx"
    workbook = Workbook()
    manufacturer = workbook.active
    manufacturer.title = "Supplier"
    manufacturer.append(("Artikelnummer", "Kurztext", "Langtext"))
    manufacturer.append(("XLSX-001", "Whiteboard", DESCRIPTION))
    ordinary = workbook.create_sheet("Generic")
    ordinary.append(("SKU", "Name", "Description"))
    ordinary.append(("XLSX-002", "Whiteboard", DESCRIPTION))
    workbook.save(xlsx)
    workbook.close()

    datanorm = directory / "supplier.001"
    datanorm.write_bytes(f"V;Version 5\nA;N;DAT-001;;Whiteboard;{DESCRIPTION}\n".encode("cp850"))
    return {"bmecat": bmecat, "csv": csv, "xlsx": xlsx, "datanorm": datanorm}


def verify(records, expected):
    if [row["ProductId"] for row in records] != expected:
        raise ValueError("The preview did not preserve all supplier product IDs in order")
    for row in records:
        entry = row["Classification"][0]
        if row["ProductId"] is None:
            if (entry["Status"] != "invalid_input" or entry["Confidence"] is not None
                    or entry["Reason"] != {"Code": "missing_product_id"}):
                raise ValueError("A supplier article without an identifier was not explicitly rejected")
            continue
        detail = entry["EzBaseClassification"]
        leaf = "/".join(detail[f"Classification{depth}Id"] for depth in range(1, 5)) if detail else None
        if entry["Status"] != "classified" or leaf != OFFICE_LEAF:
            raise ValueError(f"A clear office fixture was not classified exactly: {row['ProductId']}")
        confidence = entry["Confidence"]
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError("The calibrated preview did not return a bounded probability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    paths = fixtures(FOLDER / f"{config['id']}-fixtures")
    expected = {"bmecat": ["BME-001", None], "csv": ["CSV-001"],
                "xlsx": ["XLSX-001", "XLSX-002"], "datanorm": ["DAT-001"]}
    env = {
        **os.environ, "AGENTTRAINED_BUNDLE": str(TASK / "deliverables/Cliscript"),
        "AGENTTRAINED_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("EZBASE_AGENT", None)
    launcher = SOURCE_TASK / "deliverables/Cliscript/classify"
    direct = {}
    info = json.loads(subprocess.check_output([launcher, "--preview-info"], env=env, timeout=40))
    if info.get("confidenceProfile") != config["profile_id"]:
        raise ValueError("The live launcher did not resolve the signed confidence profile")
    for name, path in paths.items():
        direct[name] = json.loads(subprocess.check_output([launcher, "--input", path], env=env, timeout=100))
        verify(direct[name], expected[name])
    bun = shutil.which("bun")
    if bun is None:
        raise RuntimeError("Bun is required to smoke-test the WebTest upload handler")
    uploaded = {name: str(path) for name, path in paths.items() if name != "datanorm"}
    env.update(EZBASE_UPLOAD_SERVER=str(ROOT / config["server"]), EZBASE_UPLOAD_FIXTURES=json.dumps(uploaded))
    web = json.loads(subprocess.check_output([bun, "-e", BUN_UPLOAD], env=env, cwd=ROOT, timeout=240))
    if web["info"] != info:
        raise ValueError("The WebTest reports a different model, catalog, or confidence profile")
    for name, records in web["results"].items():
        verify(records, expected[name])
        if records != direct[name]:
            raise ValueError(f"WebTest and the direct CLI disagree for {name}")
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {
        "info": info, "direct": direct, "web": web["results"],
        "fixtures": {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)} for name, path in paths.items()},
        "seconds": monotonic() - began,
    })
    update_current(phase="Verified the supplier reader through the active CLI and Bun upload handler",
                   hill_metrics={"direct results": sum(map(len, direct.values())),
                                 "matched upload results": sum(map(len, web["results"].values()))},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
