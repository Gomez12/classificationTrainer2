"""Freeze reviewer-identified real products from verified catalog PDF table rows."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current


def fold(value):
    return " ".join(value.casefold().split())


def extract_pages(path):
    tool = shutil.which("pdftotext")
    if tool is None:
        raise RuntimeError("Poppler text extraction is unavailable")
    result = subprocess.run((tool, "-layout", str(path), "-"), check=True, capture_output=True, timeout=56)
    if len(result.stdout) > 10 * 1024 * 1024:
        raise ValueError("The PDF's layout text exceeds its review budget")
    return result.stdout.decode("utf-8").split("\f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    path = ROOT / config["pdf"]
    pages = extract_pages(path)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    verified_cases, IDs, groups = [], set(), set()
    for case in config["reviewed"]:
        page = pages[case["page"] - 1]
        match = re.compile(r"^\s*" + r"\s+".join(map(re.escape, case["product_id"].split()))
                           + r"\s{2,}" + re.escape(case["row_code"]) + r"\b")
        lines = [index for index, line in enumerate(page.splitlines(), 1) if match.match(line)]
        if len(lines) != 1 or any(fold(fragment) not in fold(page) for fragment in case["source_cues"]):
            raise ValueError(f"Article {case['product_id']} does not have verified row and heading evidence")
        target = case["expected"]
        family = target.rpartition("/")[0]
        if target not in catalog.leaves or family in groups or case["product_id"] in IDs:
            raise ValueError("The reviewed PDF outputs have repeated identities or invalid catalog references")
        IDs.add(case["product_id"])
        groups.add(family)
        fingerprint = sha256(f"{config['inputs'][config['pdf']]}|{case['product_id']}".encode()).hexdigest()
        row = {"id": f"pdf-verified-{fingerprint[:20]}", "source": path.name, "source_group_sha256": fingerprint,
               "location": f"page:{case['page']}:line:{lines[0]}", "product_id": case["product_id"], "group": family,
               "expected": target, "kind": "exact", "language": "en", "fixture_language": "en",
               "format": "reviewed PDF catalogue table", "scope_evidence": "verified PDF article",
               "evidence": case["reviewed_evidence"], "rationale": case["rationale"]}
        row["menu"] = candidate_menus(row, menu_views(index, row, terms, evidence_terms),
                                      lexical, role, product_fields)["fused_eight"]
        verified_cases.append(row)
    checkpoint = verify_checkpoint(config["adapter"])
    verify_panel_exposure({row["id"]: row for row in verified_cases}, checkpoint)
    panel = persist(FOLDER / f"{config['id']}-reviewed-evidence.jsonl.gz", verified_cases)
    offered = sum(row["expected"] in row["menu"] for row in verified_cases)
    out = FOLDER / f"{config['id']}.json"
    write_json(out, {"catalog": catalog.version, "panel": panel, "training_eligible": False,
                     "offered_exact_options": offered, "source_sha256": config["inputs"][config["pdf"]],
                     "catalog_departments": Counter(row["expected"].split("/")[0] for row in verified_cases),
                     "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(verified_cases)} PDF table articles with independently reviewed catalog labels",
                   hill_metrics={"reviewed PDF articles": len(verified_cases), "exact choice available": offered},
                   provenance={"path": out.relative_to(ROOT).as_posix(), "sha256": digest(out)}, device="cpu")


if __name__ == "__main__":
    main()
