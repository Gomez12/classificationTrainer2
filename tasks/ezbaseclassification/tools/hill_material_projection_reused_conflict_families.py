"""Freeze new positive material evidence from families previously used as only conflict controls."""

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
from hill_material_projection_confirmation import pair_for
from hill_model import assert_inputs
from hill_physical_variant_panels import case_evidence
from hill_reviewed_material_panels import validated_pairs
from teacher import FOLDER, RELEASE, update_current


def prepare(config, catalog):
    allowed = validated_pairs(catalog)
    excluded = {row["group"] for panel in config["exclude_positive_panels"] for row in normalized_rows(panel)}
    groups = set()
    rows, locales, scope = [], Counter(), Counter()
    for row in normalized_rows(config["source_panel"]):
        if row["kind"] != "review":
            continue
        group, locale = row["group"], row["language"]
        if group in excluded or group in groups:
            raise ValueError("A prior positive panel has already used this material family")
        groups.add(group)
        alternate, chosen = row["possible_leaves"]
        if chosen not in row["menu"] or alternate not in row["menu"]:
            raise ValueError("The original contrast menu lacks one of its physical alternatives")
        axis, options = pair_for({**row, "expected": chosen, "required_distractors": [alternate]}, allowed)
        title, value = options[chosen]
        other_caption = catalog.labels(alternate, locale)[-1]
        mode = "explicit physical property" if locales[locale] % 5 == 4 else "separate offered variant"
        locales[locale] += 1
        text = case_evidence(locale, axis, title, value, other_caption, options[alternate][1], mode)
        projected = project_separate_variant(text, row["menu"], catalog, locale)
        if (text != projected) != (mode == "separate offered variant"):
            raise ValueError("The recorded separate offer and available choices do not agree")
        scope[mode] += 1
        rows.append({**row, "id": f"material-reused-conflict-positive-{len(rows)+1:03}", "parent_case_id": row["id"],
                     "kind": "exact", "expected": chosen, "possible_leaves": [], "required_distractors": [alternate],
                     "evidence": text, "challenger_evidence": projected, "scope_evidence": mode,
                     "training_variant": mode,
                     "rationale": "The alternate material is now explicitly supplied, and the competing material is not part of the order."})
    if len(rows) != config["expected_records"]:
        raise ValueError("The additional positive material panel is incomplete")
    return rows, locales, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    rows, locales, scope = prepare(config, catalog)
    verify_panel_exposure({row["id"]: row for row in rows}, verify_checkpoint(config["adapter"]))
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), rows)
    write_json(path, {"panel": panel, "groups": len(rows), "languages": locales, "scopes": scope,
                      "catalog": catalog.version, "training_eligible": False,
                      "original_family_use": "conflicting material controls", "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(rows)} additional separate-offer material case families",
                   hill_metrics=dict(scope), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                         "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
