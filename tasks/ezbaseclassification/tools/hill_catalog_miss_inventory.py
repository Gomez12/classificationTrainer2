"""Separate previously measured catalog misses by exposure and failure mechanism."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def caption(catalog, path, locale):
    return catalog.labels(path, catalog.language(locale, path))[-1] if path else None


def mechanism(row, expected_caption, issued_caption):
    target, result, menu = (row[field] for field in ("expected", "prediction", "menu"))
    if target not in menu:
        return "exact option absent"
    if result is None:
        return "model review despite exact option"
    if expected_caption and issued_caption and literal(expected_caption) == literal(issued_caption):
        return "same terminal caption"
    if target.rpartition("/")[0] == result.rpartition("/")[0]:
        return "different sibling"
    if target.split("/")[0] == result.split("/")[0]:
        return "different family in department"
    return "different department"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    config = read_json(args.config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    manifest = read_json(ROOT / config["coverage_configuration"])
    catalog_proof = list(normalized_rows(config["per_leaf"]))
    missing = {row["path"]: row for row in catalog_proof
               if not (row["independent_model"].get("exact") or row["diagnostic_model"].get("exact"))}
    if len(catalog_proof) != len(catalog.leaves) or set(row["path"] for row in catalog_proof) != set(catalog.leaves):
        raise ValueError("The coverage inventory differs from the current truth set")
    exact_supplement = {row["expected"] for row in source_rows(config["supplemental_trace"])
                        if row["expected"] and row["expected"] == row["prediction"]}
    resolved = missing.keys() & exact_supplement
    remaining = missing.keys() - resolved
    seen, by_role, methods = {}, defaultdict(Counter), Counter()
    families, branch_counts = set(), Counter()
    examples = defaultdict(list)
    for exposure, traces in (("independent model", manifest["model_traces"]),
                             ("catalog diagnostic", manifest["diagnostic_model_traces"])):
        for descriptor in traces:
            for row in source_rows(descriptor):
                expected = row["expected"]
                if expected not in remaining:
                    continue
                if expected in seen or row["prediction"] == expected:
                    raise ValueError("A catalog miss conflicts with the recorded per-leaf summary")
                locale = row.get("choice_locale") or row.get("language")
                if locale == "und" or not locale:
                    locale = row.get("fixture_language") or "nl-NL"
                expected_caption, issued_caption = (caption(catalog, path, locale)
                                                    for path in (expected, row["prediction"]))
                reason = mechanism(row, expected_caption, issued_caption)
                group = expected.rpartition("/")[0]
                families.add(group)
                branch_counts[expected.split("/")[0]] += 1
                methods[reason] += 1
                by_role[exposure][reason] += 1
                record = {"id": row["id"], "expected": expected, "group": group,
                          "choice_locale": row.get("choice_locale"), "fixture_language": row["fixture_language"],
                          "menu": row["menu"], "prediction": row["prediction"], "answer": row.get("answer"),
                          "gap": row.get("gap"), "expected_caption": expected_caption,
                          "issued_caption": issued_caption, "mechanism": reason,
                          "scope": exposure, "source": descriptor["path"], "arm": descriptor.get("arm"),
                          "fitting_exposure": descriptor.get("fitted_leaf")}
                seen[expected] = record
                if len(examples[reason]) < 3:
                    examples[reason].append(record)
    if seen.keys() != remaining:
        raise ValueError("The original scored evidence is missing one or more catalog paths")
    output = FOLDER / f"{config['id']}.json"
    artifact = persist(FOLDER / f"{config['id']}-misses.jsonl.gz", (seen[path] for path in sorted(seen)))
    result = {"catalog": catalog.version, "previously_without_exact": len(missing),
              "recovered_by_supplement": len(resolved), "remaining_without_exact": len(remaining),
              "affected_families": len(families), "by_scope": by_role, "by_mechanism": methods,
              "by_department": branch_counts, "examples": examples, "cases": artifact,
              "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Audited {len(remaining)} previously measured catalog paths without an exact result",
                   hill_metrics={"eligible unmatched paths": len(remaining), "affected catalog families": len(families)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
