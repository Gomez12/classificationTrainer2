"""Offer catalog paths for explicitly described industrial connectors and couplings."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


AMP_CONNECTOR = re.compile(r"stekker amp \d+-polig bedraadbaar\b")
AMP_LEAD = re.compile(r"aansluitkabel met stekker amp \d+-polig\b")
QS_FITTING = re.compile(r"stekkerverbinding qs-g\s+\d+/\d+-(\d+)\b")
MATCHING_OPTIONS = {"complete AMP connector": "20323/277233/277249/277261",
                    "wired AMP connection lead": "20323/20384/20422/20425",
                    "straight threaded pneumatic push-in fitting": "20876/20877/20880/345206"}


def identified_article(evidence):
    names = {literal(value) for field in evidence.split(" | ")
             if (value := field.removeprefix("Name: ")) != field}
    if len(names) != 1:
        return None
    name, = names
    description = literal(evidence)
    if AMP_CONNECTOR.match(name) and "contactpennen" in name:
        return "complete AMP connector"
    if AMP_LEAD.match(name) and "voorbedraad" in name and "kabellengte" in description:
        return "wired AMP connection lead"
    fitting = QS_FITTING.match(name)
    if fitting and f"voor slang ø {fitting[1]} mm" in description:
        return "straight threaded pneumatic push-in fitting"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    if set(MATCHING_OPTIONS.values()) - valid:
        raise ValueError("A reviewed industrial product path is unavailable")
    results, changes, counts = [], [], Counter()
    for row in normalized_rows(config["panel"]):
        before = row["menu"]
        cue = identified_article(row["evidence"]) if row["language"] == "nl-NL" else None
        path = MATCHING_OPTIONS.get(cue)
        after = before
        if path and path not in before:
            after = [path, *before][:8]
            changes.append({"id": row["id"], "product_id": row["product_id"], "cue": cue, "proposed_path": path,
                            "dropped_last": before[7:]})
        counts["records"] += 1
        counts["reference expected offered"] += bool(row["expected"] and row["expected"] in before)
        counts["candidate expected offered"] += bool(row["expected"] and row["expected"] in after)
        counts["review controls affected"] += bool(not row["expected"] and before != after)
        results.append({**row, "candidate_menu": after})
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", results)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panel": panel, "counts": counts, "changes": changes,
                        "seconds": monotonic() - started})
    update_current(phase=f"Checked {len(results)} native product menus for explicitly described fittings and connectors",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
