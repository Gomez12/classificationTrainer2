"""Freeze reviewed product evidence and scoped no-choice controls from new downloads."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(cli.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    source = {row["id"]: row for row in normalized_rows(config["source"])}
    checkpoint = verify_checkpoint(config["adapter"])
    groups, identities = set(), set()
    cases = []
    for item in config["reviewed"]:
        item_id, expected, rationale = (item[key] for key in ("id", "expected", "rationale"))
        sample = source[item_id]
        if sample["label_status"] != "awaiting independent review" or not rationale:
            raise ValueError("The reviewed item needs its source evidence and rationale")
        if expected is not None and expected not in valid:
            raise ValueError("A reviewed classification falls outside the current catalog")
        group = expected.rpartition("/")[0] if expected else item["semantic_group"]
        if group in groups or sample["source_group_sha256"] in identities:
            raise ValueError("A product or semantic family appears twice in the reviewed panel")
        groups.add(group)
        identities.add(sample["source_group_sha256"])
        kind = "exact" if expected else "review"
        scope = "locally verified exact" if expected else item["scope"]
        cases.append({**sample, "source": sample["file"], "group": group, "expected": expected, "kind": kind,
                      "format": sample["source_format"], "fixture_language": sample["language"],
                      "scope_evidence": scope, "rationale": rationale,
                      "label_status": "manually reviewed against actual product evidence and current catalog choices"})
    verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
    report_path = FOLDER / f"{config['id']}.json"
    panel = persist(FOLDER / f"{config['id']}-fixed-input.jsonl.gz", cases)
    write_json(report_path, {"catalog": catalog.version, "panel": panel, "source": config["source"],
                            "scope": Counter(row["scope_evidence"] for row in cases), "training_eligible": False,
                            "supplier_scopes": Counter(row["supplier_group"] for row in cases),
                            "formats": Counter(row["format"] for row in cases),
                            "languages": Counter(row["language"] for row in cases),
                            "exact_offered": sum(bool(row["expected"] and row["expected"] in row["menu"]) for row in cases),
                            "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(cases)} manually reviewed downloaded articles for paired inference",
                   breadth_datasets={"verified source cases": len(cases), "distinct product groups": len(groups)},
                   provenance={"path": report_path.relative_to(ROOT).as_posix(), "sha256": digest(report_path)}, device="cpu")


if __name__ == "__main__":
    main()
