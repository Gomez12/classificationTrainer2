"""Check issued sibling choices against a unique explicitly supplied material."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_material_context import PATTERNS, fields, material_value
from hill_model import assert_inputs
from hill_reviewed_material_panels import independent_materials
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def catalogue_index(catalog):
    names = defaultdict(set)
    captions = {}
    for locale, pattern in PATTERNS.items():
        for path in catalog.leaves:
            title = catalog.labels(path, locale)[-1]
            if match := pattern.search(title or ""):
                stem = literal(title[:match.start()].rstrip(", "))
                material = material_value(match[1], locale)
                names[locale, stem, material].add(path)
                captions[locale, path] = stem, material
    return names, captions


def conflicting_issued_sibling(evidence, issued, menu, locale, index, captions):
    if not issued or (locale, issued) not in captions:
        return None
    chunks, titles, materials, _, _ = fields(evidence, locale)
    if len(chunks) != 2 or len(titles) != 1 or len(materials) != 1:
        return None
    title = literal(titles[0][1])
    material = material_value(materials[0][1], locale)
    stem, selected_material = captions[locale, issued]
    if title != stem or not independent_materials(material, selected_material):
        return None
    paths = index[locale, title, material]
    if len(paths) != 1:
        return None
    supported, = paths
    if supported in menu and supported.rpartition("/")[0] == issued.rpartition("/")[0]:
        return supported
    return None


def comparison(config, names, captions):
    rows = {row["id"]: row for row in normalized_rows(config["panel"])}
    seen, pairs, examples = set(), [], []
    counts = Counter()
    for trace in source_rows(config["trace"]):
        recorded = trace[config.get("arm", "reference")]
        identity = recorded["id"]
        case = rows[identity]
        text, locale = trace["evidence"], trace["choice_locale"]
        if (identity in seen or text != case["evidence"] or recorded["menu"] != case["menu"] or
                any(case[field] != recorded[field] for field in ("group", "expected", "language", "format"))):
            raise ValueError("The archived choice does not belong to the frozen case")
        seen.add(identity)
        before = recorded["prediction"]
        after = conflicting_issued_sibling(text, before, recorded["menu"], locale, names, captions)
        if after:
            counts["detected incompatible chosen sibling"] += 1
            examples.append({"id": identity, "expected": case["expected"], "evidence": text,
                             "original": before, "supported": after})
        pairs.append((recorded, {**recorded, "prediction": after or before}))
    if seen != rows.keys():
        raise ValueError("Missing frozen material comparison outcomes")
    return {"families": len({row["group"] for row in rows.values()}), "baseline": summarize(a for a, _ in pairs),
            "challenger": summarize(b for _, b in pairs), "paired": paired_measures(pairs),
            "counts": counts, "changes": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    index, captions = catalogue_index(catalog)
    result = FOLDER / f"{config['id']}.json"
    cohorts = {name: comparison(scope, index, captions) for name, scope in config["cohorts"].items()}
    write_json(result, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Checked explicit material against already issued exact-family choices",
                   hill_metrics={name: len(value["changes"]) for name, value in cohorts.items()}, device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
