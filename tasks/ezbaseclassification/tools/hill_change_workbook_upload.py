"""Verify compact-code review and descriptive controls through the normal upload entry points."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from openpyxl import Workbook

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_preview_smoke import verify
from hill_model import assert_inputs
from hill_preview_supplier_uploads import BUN_UPLOAD, DESCRIPTION, OFFICE_LEAF
from hill_supplier_change_workbook import change_rows
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.change_workbook import (
    CHANGE_COLUMNS, compact_model_identifier,
)
from teacher import FOLDER, SOURCE_TASK, TASK, update_current


def fixture(path, source, product_ids):
    rows = {str(row["bestellnummer"]): row for _, _, row in change_rows(source)
            if str(row["bestellnummer"]) in product_ids}
    if set(rows) != set(product_ids) or any(not compact_model_identifier(row["typ"]) for row in rows.values()):
        raise ValueError("The smoke test did not select the pinned assortment model codes")
    headers = sorted(CHANGE_COLUMNS)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Assortment changes"
    sheet.append([*headers, "Kurztext", "Langtext"])
    for sku in product_ids:
        sheet.append([rows[sku].get(key) for key in headers])
    positive = {**rows[product_ids[0]], "bestellnummer": "PREVIEW-CONTROL-01"}
    sheet.append([*(positive.get(key) for key in headers), "Whiteboard", DESCRIPTION])
    standard = workbook.create_sheet("Standard input")
    standard.append(["SKU", "Name", "Description"])
    standard.append(["PREVIEW-CONTROL-02", "Whiteboard", DESCRIPTION])
    workbook.save(path)
    workbook.close()


def verify_results(results, codes):
    ids = [*codes, "PREVIEW-CONTROL-01", "PREVIEW-CONTROL-02"]
    if [row["ProductId"] for row in results] != ids:
        raise ValueError("The upload changed the registered workbook order numbers")
    for row in results[:len(codes)]:
        verify(row, "needs_review", "insufficient_information")
    for row in results[len(codes):]:
        entry = verify(row, "classified")
        detail = entry["EzBaseClassification"]
        if "/".join(detail[f"Classification{depth}Id"] for depth in range(1, 5)) != OFFICE_LEAF:
            raise ValueError("The workbook change lost a protected exact decision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    path = FOLDER / f"{config['id']}-compact-supplier-sample.xlsx"
    fixture(path, ROOT / config["source"], config["product_ids"])
    env = {**os.environ, "AGENTTRAINED_BUNDLE": str(TASK / "deliverables/Cliscript"),
           "AGENTTRAINED_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("EZBASE_AGENT", None)
    launcher = SOURCE_TASK / "deliverables/Cliscript/classify"
    info = json.loads(subprocess.check_output([launcher, "--preview-info"], env=env, timeout=40))
    if info.get("confidenceProfile") != config["profile_id"]:
        raise ValueError("The direct launcher loaded a different confidence artifact")
    direct = json.loads(subprocess.check_output([launcher, "--input", path], env=env, timeout=100))
    verify_results(direct, config["product_ids"])
    bun = shutil.which("bun")
    if bun is None:
        raise FileNotFoundError("Bun is required for the existing WebTest upload smoke test")
    env.update(EZBASE_UPLOAD_SERVER=str(ROOT / config["server"]),
               EZBASE_UPLOAD_FIXTURES=json.dumps({"change-workbook": str(path)}))
    web = json.loads(subprocess.check_output([bun, "-e", BUN_UPLOAD], cwd=ROOT, env=env, timeout=120))
    if web["info"] != info or web["results"]["change-workbook"] != direct:
        raise ValueError("WebTest and the normal CLI disagree on the workbook results")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"fixture": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
                        "profile": info, "results": direct, "paired_rows": len(direct),
                        "seconds": monotonic() - started})
    update_current(phase="Verified the workbook review in the normal CLI and WebTest upload route",
                   hill_metrics={"matching JSON rows": len(direct)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
