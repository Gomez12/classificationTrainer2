"""Compare alternate shortlist views that suppress explicit host-model context."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import DESCRIPTION_FIELDS, TITLE_FIELDS
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, ranked_union, record_measure
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


HOST_FIELDS = {
    "fits on model", "fits on models", "compatible models", "compatible with model",
    "geschikt voor model", "geschikt voor modellen", "passend op makita model",
    "passend op model", "passend voor model", "toepasbaar op model",
    "adapté à", "compatible avec modèle", "modèles compatibles", "passend für modell",
    "kompatible modelle", "geeignet für modell", "passend zu modell",
}
EXCLUSION_SUFFIX = (
    r"niet meegeleverd|niet inbegrepen|not included|not supplied|non fourni(?:e)?s?|non inclus(?:e)?s?|"
    r"nicht im lieferumfang|nicht mitgeliefert"
)
EXCLUSION_NOTE = re.compile(r"\([^()]{0,80}\b(?:" + EXCLUSION_SUFFIX + r")\s*\)", re.IGNORECASE)
SHORT_EXCLUSION = re.compile(r"\s*(?:" + EXCLUSION_SUFFIX + r")\s*\Z", re.IGNORECASE)


def focus_evidence(evidence):
    fields = [(part, *part.partition(": ")) for part in evidence.split(" | ")]
    clear_item = any(sep and folding(name) in TITLE_FIELDS and len(folding(value)) > 3 and
                     re.search(r"[^\W\d_]", value) and not EXCLUSION_NOTE.search(value)
                     for _, name, sep, value in fields)
    if not clear_item:
        return evidence, set()
    kept, changes = [], set()
    for part, name, sep, value in fields:
        label = folding(name)
        if sep and label in HOST_FIELDS and value.strip():
            changes.add("named host model field")
            continue
        if sep and label not in TITLE_FIELDS:
            notes = list(EXCLUSION_NOTE.finditer(value))
            if notes:
                changes.add("explicit exclusion note")
                if label not in DESCRIPTION_FIELDS and len(notes) == 1 and notes[0].end() == len(value):
                    marker = notes[0][0][1:-1]
                    prefix = value[:notes[0].start()]
                    if SHORT_EXCLUSION.fullmatch(marker) and not any(sign in prefix for sign in (",", ";", "\n")):
                        continue
                part = f"{name}: {' '.join(EXCLUSION_NOTE.sub(' ', value).split())}"
        kept.append(part)
    return " | ".join(kept), changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    valid = set(catalog.leaves)
    exact, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    report = {}

    def build(row):
        views = menu_views(exact, row, terms, evidence_terms)
        return candidate_menus(row, views, lexical, role, product_fields)["fused_eight"]

    for name, data in config["cohorts"].items():
        baseline = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(data["menus"])} if data.get("menus") else {}
        totals, reasons = defaultdict(Counter), Counter()
        examples, selected = [], []
        seen = set()
        for sample in normalized_rows(data["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The full fingerprinted candidate comparison did not finish")
            identity = sample["id"]
            seen.add(identity)
            evidence, changes = focus_evidence(sample["evidence"])
            if baseline or changes:
                original = baseline[identity] if baseline else build(sample)
                if changes:
                    reasons.update(changes)
                    focused = build({**sample, "evidence": evidence})
                    mixed = merge_menu(original[:4], ranked_union(((1, original), (2, focused))), width=8)
                else:
                    focused = mixed = original
            else:
                continue
            menus = {"fused_eight": original, "host_context_excluded": focused, "host_context_hybrid": mixed}
            expected = sample.get("expected")
            for policy, menu in menus.items():
                if len(menu) != len(set(menu)) or set(menu) - valid:
                    raise ValueError("A content scope attempt produced invalid choices")
                record_measure(totals[policy], menu, original, expected)
                totals[policy]["changed_menu"] += menu != original
            if changes and len(examples) < 20:
                examples.append({"id": identity, "source": sample["source"], "reasons": sorted(changes), "expected": expected,
                                 "old_first": original[:3], "new_first": focused[:3],
                                 "before": sample["evidence"], "after": evidence})
            selected.append({"id": identity, "menus": menus, "changes": sorted(changes)})
        if baseline and seen != baseline.keys():
            raise ValueError("The compared supplier cohort did not reproduce the archived article identities")
        report[name] = {"rows": len(seen), "evaluated_menus": len(selected), "signals": reasons,
                        "metrics": totals, "examples": examples,
                        "menus": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", selected)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": report, "seconds": monotonic() - started})
    update_current(phase="Measured host-model and excluded component effects on shortlist coverage",
                   hill_metrics={f"{name} scope changes": stats["metrics"].get("host_context_excluded", {}).get("changed_menu", 0)
                                 for name, stats in report.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
