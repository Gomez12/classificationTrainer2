"""Compare review shortlist recall with compact and corroborated supplier evidence."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from hill_review_suggestions_intake import menu
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    DESCRIPTION_FIELDS, TITLE_FIELDS, ReferenceClassifier, load_reference,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.review_shortlist import ReviewShortlist
from teacher import FOLDER, PROGRESS, update_current


def compact_evidence(evidence):
    parts = []
    for segment in evidence.split(" | "):
        key, separator, value = segment.partition(": ")
        name = key.casefold()
        if separator and name in TITLE_FIELDS | DESCRIPTION_FIELDS:
            parts.append(f"{key}: {value[:160]}")
        if separator and name == "kind" and value:
            parts.append(f"Name: {value[:120]}")
    return " | ".join(parts) or evidence


def record_choices(classifier, index, case):
    evidence, language = case["evidence"], case["language"]
    original = menu(classifier, evidence, language)
    reason, supported = index.proposals(evidence)
    return {
        "id": case["id"], "group": case["group"], "expected": case.get("expected"),
        "evidence": evidence, "language": language, "format": case["format"], "support": reason,
        "options": {
            "baseline": original,
            "compact": menu(classifier, compact_evidence(evidence), language),
            "seeded": list(dict.fromkeys([*supported, *original]))[:10],
            "supported_only": supported[:10] if supported else original,
        },
    }


def summarize(records, catalog):
    counts = {}
    for row in records:
        expected = row["expected"]
        baseline = row["options"]["baseline"]
        for key, paths in row["options"].items():
            if len(paths) > 10 or len(paths) != len(set(paths)) or any(path not in catalog.nodes for path in paths):
                raise ValueError("A shortlist contains invalid or repeated catalog paths")
            bucket = counts.setdefault(key, Counter())
            bucket.update({"records": 1, "options": len(paths), "menus_changed": paths != baseline})
            if expected:
                bucket.update({"eligible": 1, "offered": expected in paths,
                               "added": expected in paths and expected not in baseline,
                               "lost": expected in baseline and expected not in paths})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.catalog.version != config["catalog"] or classifier.base_reference != progress["model"]:
        raise ValueError("Candidate retrieval must use the pinned catalog and checkpoint")
    index = ReviewShortlist(classifier.catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    reports = {}
    for name, descriptor in config["panels"].items():
        if name == "wd40":
            original = read_json(ROOT / descriptor["path"])["records"]
            cases = [{**row, "format": "WebshopXML"} for row in original]
        else:
            cases = rows(descriptor)
        measured = []
        for case in cases:
            if monotonic() >= stop:
                raise TimeoutError("The fixed review shortlist panel did not finish")
            measured.append(record_choices(classifier, index, case))
        reports[name] = {"metrics": summarize(measured, classifier.catalog), "records": measured,
                         "families": len({row["group"] for row in measured}),
                         "support": Counter(row["support"] for row in measured if row["support"])}
        update_current(phase=f"Compared {len(measured)} review shortlists on {name}", device="cpu")
    seconds = monotonic() - started
    result = {"backend": "cpu retrieval", "cohorts": reports, "seconds": seconds,
              "cases": sum(len(panel["records"]) for panel in reports.values())}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, result)
    update_current(phase=f"Compared review-candidate coverage across {result['cases']} matched inputs", device="cpu",
                   hill_metrics={"paired cases": result["cases"], "pairs per minute": result["cases"] * 60 / seconds},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
