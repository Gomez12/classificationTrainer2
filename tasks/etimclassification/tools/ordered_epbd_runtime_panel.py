"""Match the generic and bilingual readers on the same workbook product positions."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from tools.launch_candidate import task_path, verify_bundle
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


PARSE_LEGACY = """
import json
from pathlib import Path
import sys
from runtime.sources import spreadsheet_records
for row in spreadsheet_records(Path(sys.argv[1])):
    if row.get("product_id"):
        print(json.dumps(row))
"""


def key(row):
    return row["source"], row["ordinal"]


def selected_view(rows, product):
    locale, evidence = max(product["evidence"].items(), key=lambda item: len(item[1]))
    exemplar = rows.get(locale, next(iter(rows.values())))
    return {**exemplar, "locale": locale, "evidence": evidence[:720],
            "product_id": product["product_id"], "supplier_id": product["supplier_id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    pointer = read_json(task_path(cfg["candidate"]))
    bundle = task_path(pointer["installed_path"])
    verify_bundle(bundle, pointer)
    if pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("The generic workbook parser changed")
    workbook = Path(cfg["workbook"]["path"])
    if checksum(workbook) != cfg["workbook"]["sha256"]:
        raise ValueError("The workbook changed")
    command = [sys.executable, "-B", "-c", PARSE_LEGACY, str(workbook)]
    env = {**os.environ, "PYTHONPATH": str(bundle) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    legacy_dump = subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=90)
    legacy = {key(row): row for row in map(json.loads, legacy_dump.stdout.splitlines())}
    native = {key(row): row for row in checked_rows(cfg["native"])}
    pairs = {}
    for row in checked_rows(cfg["cohorts"]):
        pairs.setdefault(key(row), {})[row["locale"]] = row
    if any(set(rows) != {"fr", "nl"} for rows in pairs.values()):
        raise ValueError("Every audit position must have both language views")
    report = {"products": len(pairs), "matched_reader_positions": len(pairs.keys() & legacy.keys()),
              "same_ids": sum(legacy[k]["product_id"] == native[k]["product_id"]
                              for k in pairs.keys() & legacy.keys()), "panels": {}}
    if report["matched_reader_positions"] != len(pairs):
        raise ValueError("The generic reader missed an audited product position")
    for name, products in (("generic", legacy), ("native", native)):
        rows = [selected_view(views, products[position]) for position, views in pairs.items()]
        filename = f'{cfg["id"]}-{name}.jsonl'
        write_rows(filename, rows)
        report["panels"][name] = {"path": filename, "sha256": checksum(ARTIFACTS / filename),
                                  "cases": len(rows)}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
