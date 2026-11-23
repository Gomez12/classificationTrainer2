"""Reveal previous candidate labels only after an independent training-pool audit."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page


def wilson(correct, count):
    if not count:
        return None
    p = correct / count
    z = 1.96
    scale = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / scale
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * count)) / count) / scale
    return [center - radius, center + radius]


def measure(counts):
    reviewed = counts["rows"] - counts["unresolved"]
    correct = counts["independently_matched"]
    return {**counts, "provisional_exact_references": reviewed,
            "agreement_on_reviewed": correct / reviewed if reviewed else None,
            "agreement_with_all_uncertain_as_misses": correct / counts["rows"],
            "wilson_95_reviewed_only": wilson(correct, reviewed)}


def checked_asset(folder, descriptor):
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(folder) or digest(path) != descriptor["sha256"]:
        raise ValueError("Blinded review data differ from the recorded hash")
    return read_json(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    controls = spec["receipt_verification"]
    prior = progress["rounds"][controls["draw_round"] - 1]
    if prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("The independent draw must be reviewed first")
    draw = prior["training_label_audit"]
    sheet = checked_asset(folder, draw["private_review"])
    sealed = checked_asset(folder, draw["private_proposals"])
    document = folder / f"training-calibration-annotations-{prior['round']:02}.tsv"
    if (digest(document) != controls["annotation_sha256"]
            or sealed["sample_sha256"] != draw["private_review"]["sha256"]):
        raise ValueError("The independent annotations or masked proposals changed")
    catalog = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    if digest(catalog) != controls["catalog_sha256"]:
        raise ValueError("The official catalog changed during review")
    with gzip.open(catalog, "rt", encoding="utf-8") as file:
        leaves = {node.rsplit("/", 1)[1]: node for node in json.load(file)["nodes"] if node.count("/") == 3}
    annotations = [line.split("\t", 2) for line in document.read_text(encoding="utf-8").splitlines()]
    totals, by_source, by_route = Counter(), defaultdict(Counter), defaultdict(Counter)
    by_signal = defaultdict(Counter)
    receipts, seen, families = [], set(), set()
    proposals = sealed["masked_proposals"]
    for index, (row, annotation) in enumerate(zip(sheet["rows"], annotations, strict=True), 1):
        ordinal, code, rationale = annotation
        identity = row["group"]
        if int(ordinal) != index or identity in seen or not rationale.strip():
            raise ValueError("The reviewed training articles have missing or duplicate annotations")
        seen.add(identity)
        proposal = proposals[identity]
        approved = None if code == "unresolved" else leaves[code]
        if approved:
            families.add(approved.rsplit("/", 1)[0])
        vendor = proposal["supplier_hint"]
        for counter in (totals, by_source[row["source"]], by_route[proposal["specificity"]],
                        by_signal[f"{proposal['specificity']}/{proposal['disposition']}"]):
            counter["rows"] += 1
            counter["unresolved"] += not approved
            counter["independently_matched"] += approved == proposal["leaf"]
            counter["different_exact_label"] += bool(approved and approved != proposal["leaf"])
            counter["supplier_hints"] += bool(vendor)
            counter["supplier_matches_teacher"] += approved is not None and approved == vendor
        receipts.append({"group": identity, "source": row["source"], "locale": row["language"],
                         "evidence_sha256": sha256(row["evidence"].encode()).hexdigest(),
                         "origin_pool": row["pool"], "label": approved, "rationale": rationale,
                         "proposed_label": proposal["leaf"], "proposal_route": proposal["specificity"],
                         "agreement": approved == proposal["leaf"], "label_status": "teacher_provisional_training"})
    if set(proposals) != seen:
        raise ValueError("The calibration did not cover the sealed proposals")
    out = folder / f"training-source-verified-{number:02}.json"
    write_json(out, {"records": receipts, "sample": draw["private_review"],
                     "annotation_sha256": controls["annotation_sha256"]})
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {}, "updated_at": now(),
              "status": "measured", "device": "cpu", "release_eligible": False,
              "phase": "Checked the proposed source labels against blinded Teacher judgments",
              "natural_training_receipt": {"totals": measure(totals), "reviewed_families": len(families),
                   "by_source": {k: measure(v) for k, v in by_source.items()},
                   "by_route": {k: measure(v) for k, v in by_route.items()},
                   "by_signal": {k: measure(v) for k, v in by_signal.items()},
                   "local_receipt": {"path": out.relative_to(ROOT).as_posix(), "sha256": digest(out)}}}
    write_json(folder / f"result-{number:02}.json", result)
    page(report, progress, result)


if __name__ == "__main__":
    main()
