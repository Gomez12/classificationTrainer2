"""Freeze previously unscored supplier references and audit textual support."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_fresh_native import caption_anchor
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def scored_articles(path, identities):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                continue
            arms = [value, *(row for row in value.values() if isinstance(row, dict))]
            yield from (row["id"] for row in arms if "prediction" in row and row.get("id") in identities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    index = CaptionIndex(catalog)
    rows = {row["id"]: row for row in normalized_rows(config["panel"])}
    checkpoint = verify_checkpoint(config["adapter"])
    menus = {row["id"]: row["menus"] for row in normalized_rows(config["menus"])}
    if rows.keys() != menus.keys():
        raise ValueError("The supplier evidence and choices contain different identities")
    seen = {identity for path in config["seen_traces"] for identity in scored_articles(ROOT / path, rows)}
    unique = {identity: row for identity, row in rows.items() if identity not in seen}
    verify_panel_exposure(unique, checkpoint)
    counts = Counter()
    examples = []
    evidence = []
    for row in unique.values():
        if monotonic() >= stop:
            raise TimeoutError("The native provenance audit did not finish")
        independent = caption_anchor(index, row["evidence"])
        if independent and independent[0] == row["expected"]:
            grade = "exact caption corroborates annotation"
        elif independent:
            grade = "different catalog caption in evidence"
        else:
            grade = "provisional annotation only"
        counts[grade] += 1
        evidence.append({**row, "reference_grade": grade})
        if independent and independent[0] != row["expected"] and len(examples) < 12:
            examples.append({"id": row["id"], "source": row["source"], "expected": row["expected"],
                             "indicated": independent[0], "evidence": row["evidence"]})
    doc = {"panel": persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", evidence),
           "menus": persist(FOLDER / f"{config['id']}-menus.jsonl.gz",
                            ({"id": row["id"], "menus": menus[row["id"]]} for row in evidence)),
           "groups": len({row["group"] for row in evidence}), "previously_scored": len(seen),
           "reference_grade": counts, "examples": examples, "trace_sources": len(config["seen_traces"]),
           "suppliers": Counter(row["source"] for row in evidence),
           "formats": Counter(row["format"] for row in evidence),
           "languages": Counter(row["language"] for row in evidence),
           "seconds": monotonic() - started}
    artifact = FOLDER / f"{config['id']}.json"
    write_json(artifact, doc)
    update_current(phase=f"Froze {len(evidence)} unmeasured supplier references with explicit evidence grade",
                   breadth_datasets={"unmeasured native references": len(evidence), **counts}, device="cpu",
                   provenance={"path": artifact.relative_to(ROOT).as_posix(), "sha256": digest(artifact)})


if __name__ == "__main__":
    main()
