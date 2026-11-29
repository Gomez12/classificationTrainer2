"""Check physical type nominations across matched native supplier layouts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_qualified_options_panel import product_fields_with_specifications
from hill_corroborated_supplier_types import compile_rules, nominate
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products, load_reference
from teacher import FOLDER, SOURCE_TASK, update_current


FORMATS = ("flat-json", "supplier-tsv", "supplier-xlsx", "webshop-xml", "webshop-zip-xml")


def fixtures(config, rules):
    for index, record in enumerate(config["boundaries"]):
        name = record["rule"]
        family = rules[name][0].rpartition("/")[0]
        yield {"id": f"physical-type-{config['seed']}-{index:03d}", "group": family,
               "format": record.get("format", FORMATS[index % len(FORMATS)]), "kind": "physical_type_boundary",
               "source": "synthetic source type boundary", "layout": record["boundary"],
               "expected": None, "possible_leaves": [], "language": record["language"],
               "rationale": record["rationale"],
               "scope_evidence": record["boundary"], "input": record["input"], "rule": name,
               "nominated": bool(record["nominated"])}


def verify(config, catalog, rules):
    dataset = list(fixtures(config, rules))
    rejected = Counter()
    with TemporaryDirectory(dir=FOLDER, prefix="physical-type-inputs-") as directory:
        for registered, normalized in parse_batch(dataset, catalog, iter_file_products, Path(directory), rejected):
            kind, path, reason = nominate(normalized["evidence"], rules, product_fields_with_specifications)
            expected = registered["rule"] if registered["nominated"] else None
            yield {**normalized, "rule": registered["rule"], "expected_nomination": expected,
                   "actual_nomination": kind, "nominated_path": path, "decision_reason": reason,
                   "matched_expected": kind == expected}
    if rejected or len(dataset) != len({row["id"] for row in dataset}):
        raise ValueError(f"Type boundaries lost normalized source contents: {dict(rejected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    sys.path.append(str(SOURCE_TASK / "tools"))
    catalog = load_reference("cpu")[2]
    rules = compile_rules(catalog, config["rules"])
    records = list(verify(config, catalog, rules))
    coverage = defaultdict(Counter)
    for record in records:
        coverage[record["rule"]].update({"cases": 1, "matches": record["matched_expected"],
                                        "wrong_nominations": record["actual_nomination"] is not None
                                        and not record["matched_expected"]})
    errors = [record for record in records if not record["matched_expected"]]
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "groups": len({row["group"] for row in records}),
                        "formats": Counter(row["format"] for row in records), "cases": len(records),
                        "languages": Counter(row["fixture_language"] for row in records),
                        "coverage": dict(coverage), "errors": errors,
                        "panel": persist(output.with_suffix(".jsonl.gz"), records),
                        "new_model_forwards": 0, "training_eligible": False, "seconds": monotonic() - began})
    update_current(phase="Checked physical option nominations after normal supplier file parsing",
                   hill_metrics={"source boundary cases": len(records), "unexpected nominations": len(errors)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
