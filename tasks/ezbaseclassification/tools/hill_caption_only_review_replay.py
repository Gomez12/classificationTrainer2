"""Check a conservative review policy for unqualified identical catalog captions."""

import argparse
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_datasets import WORDS
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, TASK, update_current


def unqualified_caption(evidence, agreement, literal, neutral):
    for chunk in evidence.split(" | "):
        field, separator, text = chunk.partition(": ")
        key = literal(field)
        if not separator or not text:
            return False
        if key in agreement.names:
            continue
        if key in agreement.descriptions and literal(text).rstrip(".") in neutral:
            continue
        return False
    match = agreement.inspect(evidence)
    return match.reason == "ambiguous caption" and len({path.rpartition("/")[0] for path in match.paths}) > 1


def compare(cohort, agreement, literal, neutral):
    evidence = {row["id"]: row for row in normalized_rows(cohort["evidence"])}
    before, after, changes = [], [], []
    seen = set()
    for descriptor in cohort["traces"]:
        count = 0
        for row in source_rows(descriptor):
            identity = row["id"]
            case = evidence[identity]
            if identity in seen or any(row[key] != case[key] for key in ("expected", "group", "format", "language")):
                raise ValueError("A caption replay trace differs from its frozen input evidence")
            seen.add(identity)
            count += 1
            clear = row["prediction"] is not None and unqualified_caption(case["evidence"], agreement, literal, neutral)
            before.append(row)
            after.append({**row, "prediction": None} if clear else row)
            if clear:
                changes.append({"id": identity, "expected": row["expected"], "previous_path": row["prediction"]})
        if count != descriptor["records"]:
            raise ValueError("An archived caption replay trace is incomplete")
    return {"baseline": summarize(before), "challenger": summarize(after),
            "groups": len({row["group"] for row in before}), "effects": paired_measures(zip(before, after, strict=True)),
            "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    neutral = {literal(words[4]).rstrip(".") for words in WORDS.values()}
    results = {name: compare(cohort, agreement, literal, neutral) for name, cohort in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    count = sum(result["baseline"]["records"] for result in results.values())
    write_json(output, {"catalog": catalog.version, "records": count, "panels": results, "seconds": monotonic()-started})
    update_current(phase=f"Checked unqualified caption review on {count:,} matched records",
                   hill_metrics={name: len(result["changes"]) for name,result in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
