"""Test specification sentences independently in four supplier languages."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_family_calibration import split_keys
from hill_confidence_fit import rows
from hill_confidence_sold_subject_boundaries import FORMATS, TEXT, fixture, host_groups, measure
from hill_confidence_sold_subject_features import SoldSubjectEvidence
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, SOURCE_TASK, update_current


LOCAL_TEXT = {
    "nl-NL": ("Voorraadartikel", "Levering per stuk uit magazijn.",
              "Steun voor montage aan de wand", "Het geleverde artikel is", "Afdekkap voor"),
    "en": ("Stock item", "Shipped individually from stock.",
           "Bracket for mounting on a wall", "The supplied product is", "Cover for"),
    "de": ("Lagerartikel", "Einzelversand ab Lager.",
           "Winkel für die Montage an einer Wand", "Geliefert wird", "Abdeckung für"),
    "fr": ("Article en stock", "Expédié à l'unité depuis le dépôt.",
           "Support pour la pose au mur", "Le produit livré est", "Capot pour"),
}


def fixtures(catalog, selected, seed):
    records = []
    for ordinal, (leaf, locale) in enumerate(selected):
        generic, body, mount, supplied, cover = LOCAL_TEXT[locale]
        caption = catalog.nodes[leaf][locale].rstrip(".!?")
        replacement = TEXT[locale][-1]
        # Keep the source shape paired within each family while alternating layouts across families.
        punctuation = (".", ";", "!", "?")[ordinal % 4]
        values = (
            (f"{mount}{punctuation} {supplied} {caption}.", "later sentence names the sold catalogue item", False),
            (f"{cover} {caption}{punctuation} {replacement}", "first sentence names the host component", True),
        )
        for description, role, needs_review in values:
            index = ordinal + (len(FORMATS) * len(selected) if needs_review else 0)
            records.append(fixture(leaf, locale, f"{generic} SZ-{ordinal:03d}", body,
                                   {"SpecificationHeader": description}, role, index, needs_review, seed))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.append(str(SOURCE_TASK / "tools"))
    _, _, catalog, _, _, _ = load_reference("cpu")
    held_out = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    previous = {value for descriptor in config["excluded_panels"] for row in rows(descriptor)
                for key, value in split_keys(row) if key == "family"}
    selection, families = host_groups(catalog, held_out - previous, config["per_language"], config["seed"])
    panel = measure(catalog, fixtures(catalog, selection, config["seed"]), SoldSubjectEvidence(catalog, terms))
    groups = defaultdict(Counter)
    for row in panel:
        groups[row["scope_evidence"]].update({"rows": 1, "matches_expected": row["required"] == row["referred"]})
    errors = [row for row in panel if row["required"] != row["referred"]]
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {
        "catalog": catalog.version, "families": len(families), "cases": len(panel),
        "languages": Counter(row["fixture_language"] for row in panel),
        "formats": Counter(row["format"] for row in panel),
        "checks": dict(groups), "errors": errors, "new_model_forwards": 0,
        "panel": persist(path.with_suffix(".jsonl.gz"), panel), "training_eligible": False,
        "seconds": monotonic() - started,
    })
    update_current(phase="Verified specification sentence boundaries on distinct catalog families",
                   hill_metrics={"new protected families": len(families), "boundary fixtures": len(panel),
                                 "unexpected boundary results": len(errors)}, device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
