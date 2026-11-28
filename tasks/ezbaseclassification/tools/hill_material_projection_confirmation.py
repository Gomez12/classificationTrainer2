"""Freeze alternate-offer cases outside the material projection development families."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_material_context import project_separate_variant
from hill_model import assert_inputs
from hill_physical_variant_panels import case_evidence
from hill_reviewed_material_panels import validated_pairs
from teacher import FOLDER, RELEASE, update_current


def pair_for(case, pairs):
    target = case["expected"]
    alternate, = case["required_distractors"]
    for locale, axis, options in pairs.get(case["group"], ()):
        if locale == case["language"] and {option[0] for option in options} == {target, alternate}:
            return axis, {option[0]: option[1:] for option in options}
    raise ValueError(f"Missing reviewed physical contrast for {case['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    pairs = validated_pairs(catalog)
    excluded = {case["group"] for panel in config["excluded_panels"] for case in normalized_rows(panel)}
    counts = Counter()
    cases = []
    for row in normalized_rows(config["source_panel"]):
        if not row["expected"]:
            continue
        if row["group"] in excluded:
            raise ValueError("Confirmation reuses a material projection family")
        locale = row["language"]
        alternate, = row["required_distractors"]
        axis, pair = pair_for(row, pairs)
        name, material = pair[row["expected"]]
        _, alternate_material = pair[alternate]
        offer = catalog.labels(alternate, locale)[-1]
        mode = "separate offered variant" if counts[locale] % 4 != 3 else "explicit physical property"
        evidence = case_evidence(locale, axis, name, material, offer, alternate_material, mode)
        projected = project_separate_variant(evidence, row["menu"], catalog, locale)
        if (projected != evidence) != (mode == "separate offered variant"):
            raise ValueError("Article evidence does not match the configured projection scope")
        counts[locale] += 1
        cases.append({**row, "id": f"material-projection-confirmation-{len(cases) + 1:04}",
                      "parent_case_id": row["id"], "evidence": evidence, "challenger_evidence": projected,
                      "scope_evidence": mode, "training_variant": mode,
                      "rationale": "The supplied material and shared product name identify one reviewed catalog sibling."})
    if len(cases) != config["expected_records"] or len({case["group"] for case in cases}) != len(cases):
        raise ValueError("The material projection confirmation is incomplete or repeats a family")
    verify_panel_exposure({case["id"]: case for case in cases}, verify_checkpoint(config["adapter"]))
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", cases)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panel": panel, "source_panel": config["source_panel"],
                        "groups": len(cases), "languages": counts,
                        "modes": Counter(case["scope_evidence"] for case in cases),
                        "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(cases)} material cases outside the projection development families",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
