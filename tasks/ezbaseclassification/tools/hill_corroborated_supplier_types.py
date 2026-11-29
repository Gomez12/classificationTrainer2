"""Compare short-menu recall with corroborated supplier product types."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_guarded_standard_options import contradictory_axes
from hill_model import assert_inputs
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


REFERENCE_ONLY = re.compile(
    r"\b(?:compatible with|fits|for use with|geschikt voor|past op|passend für|"
    r"geeignet für|passt zu|adapté à|compatible avec)\b"
)
OPTION_ONLY = re.compile(
    r"\b(?:available as|available in|also available|leverbaar in|ook verkrijgbaar|"
    r"wahlweise|auch erhältlich|erhältlich in|disponible en)\b"
)


def source_fields(evidence, product_fields):
    fields = []
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        fields.append(f"Name: {value}" if separator and literal(key) in {"product", "produit"} else part)
    return map(literal, product_fields(" | ".join(fields)))


def compile_rules(catalog, rules):
    captions = defaultdict(list)
    locales = {rule["catalog_locale"] for rule in rules}
    for leaf in catalog.leaves:
        for locale in locales:
            labels = tuple(literal(label or "") for label in catalog.labels(leaf, locale)[2:])
            captions[locale, labels].append(leaf)
    compiled = {}
    for rule in rules:
        labels = tuple(map(literal, rule["catalog_labels"]))
        paths = captions[rule["catalog_locale"], labels]
        if len(paths) != 1 or rule["id"] in compiled:
            raise ValueError(f"Product type must resolve to one unique current path: {rule['id']}")
        compiled[rule["id"]] = (
            paths[0],
            {field: [re.compile(pattern) for pattern in rule.get(field, ())]
             for field in ("title", "evidence", "exclude")},
        )
    return compiled


def nominate(evidence, type_rules, product_fields):
    if contradictory_axes(evidence):
        return None, None, "conflicting typed attributes"
    title, description, attributes = source_fields(evidence, product_fields)
    full = " ".join((title, description, attributes))
    title = REFERENCE_ONLY.split(title, maxsplit=1)[0]
    supported = " ".join(OPTION_ONLY.split(REFERENCE_ONLY.split(value, maxsplit=1)[0], maxsplit=1)[0]
                         for value in (title, description, attributes))
    matches = [(key, path) for key, (path, match) in type_rules.items()
               if title and supported and all(pattern.search(title) for pattern in match["title"])
               and all(pattern.search(supported) for pattern in match["evidence"])
               and not any(pattern.search(full) for pattern in match["exclude"])]
    if len(matches) == 1:
        key, path = matches[0]
        return key, path, "corroborated sold type"
    return None, None, "competing supported types" if matches else "no supported type"


def measure(rows, type_rules, product_fields):
    totals = defaultdict(Counter)
    output = []
    for row in rows:
        expected, reference = row["expected"], row["menu"]
        kind, supplied_path, reason = nominate(row["evidence"], type_rules, product_fields)
        candidate = merge_menu([supplied_path], reference, width=8) if supplied_path and supplied_path not in reference else reference
        for bucket in ("all", row.get("panel", "panel"), f"language:{row['language']}"):
            summary = totals[bucket]
            record_measure(summary, candidate, reference, expected)
            summary.update({"changed_menus": reference != candidate, "matched_types": bool(kind),
                            "matched_controls": bool(kind and not expected),
                            "to_wrong_type": bool(kind and expected and supplied_path != expected)})
        output.append({**row, "candidate_menu": candidate, "supplied_type": kind,
                       "supplied_type_path": supplied_path, "supplied_type_reason": reason})
    return output, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.role_retrieval import product_fields

    if config.get("include_named_specifications"):
        from hill_confidence_qualified_options_panel import product_fields_with_specifications

        product_fields = product_fields_with_specifications
    catalog = Catalog(ROOT / config["current_catalog"])
    rules = compile_rules(catalog, config["rules"])
    cases = list(normalized_rows(config["panel"]))
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("The supplier type panel has repeated article identities")
    rows, totals = measure(cases, rules, product_fields)
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), rows)
    write_json(path, {"catalog": catalog.version, "panel": panel, "metrics": totals,
                      "input_panel": config["panel"], "paths": {key: value[0] for key, value in rules.items()},
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Compared independent supplier type evidence on {len(rows)} short menus",
                   hill_metrics=dict(totals["all"]), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
