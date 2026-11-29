"""Verify sold-subject guard boundaries through real supplier readers."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import LOCALES, folding, order
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_family_calibration import split_keys
from hill_confidence_fit import rows
from hill_confidence_sold_subject_features import ROLE_LABELS, SoldSubjectEvidence
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.preview_input import iter_file_products
from teacher import FOLDER, SOURCE_TASK, update_current


FORMATS = ("flat-json", "supplier-tsv", "supplier-xlsx", "webshop-xml", "webshop-zip-xml")
HOST_ROOTS = ("10838", "17148", "9065", "20323", "2508", "16219", "18438", "7819")
SIGN_SECTION = "9065/10413"
TEXT = {
    "nl-NL": ("Pictogram", "Materiaal", "zelfklevende folie", "Afdekkap voor",
              "Het volledige artikel wordt geleverd met een apart identificatie-etiket.",
              "Losse bedrukte markering, 100 x 100 mm.", "Losse vervangende afdekkap, per stuk."),
    "en": ("Sticker", "Material", "vinyl sticker", "Cover for",
           "The complete product ships with a separate identification label.",
           "Printed identification label, 100 x 100 mm.", "Replacement cover, ordered individually."),
    "de": ("Etikett", "Material", "selbstklebende Folie", "Abdeckung für",
           "Der vollständige Artikel wird mit einem separaten Etikett geliefert.",
           "Bedrucktes Kennzeichen, 100 x 100 mm.", "Einzeln bestellbare Ersatzabdeckung."),
    "fr": ("Pictogramme", "Matière", "autocollant vinyle", "Capot pour",
           "Le produit complet est livré avec une étiquette distincte.",
           "Marquage imprimé séparé, 100 x 100 mm.", "Couvercle de remplacement vendu séparément."),
}


def family(leaf):
    return leaf.rpartition("/")[0]


def host_groups(catalog, available, per_language, seed):
    forbidden = {token for forms in ROLE_LABELS.values() for form in forms for token in folding(form).split()}
    roots = defaultdict(list)
    for path in catalog.leaves:
        branch = path.split("/", 1)[0]
        if family(path) not in available or branch not in HOST_ROOTS or path.startswith(SIGN_SECTION + "/"):
            continue
        if all(value and not forbidden.intersection(folding(value).split()) for value in catalog.nodes[path].values()):
            roots[branch].append(path)
    used, selected = set(), []
    for language_index, locale in enumerate(LOCALES):
        for position in range(per_language):
            branch = HOST_ROOTS[(position + language_index) % len(HOST_ROOTS)]
            items = sorted(roots[branch], key=lambda path: order(seed, f"{locale}|{path}"))
            for path in items:
                label = catalog.nodes[path].get(locale)
                if family(path) not in used and label and 2 <= len(folding(label).split()) <= 7:
                    used.add(family(path))
                    selected.append((path, locale))
                    break
            else:
                raise ValueError("The independent boundary sample cannot meet its family and locale quotas")
    return selected, used


def fixture(leaf, locale, name, body, attributes, role, sample, should_refer, seed):
    return {
        "id": f"role-boundary-{seed}-{sample:04d}", "group": family(leaf), "format": FORMATS[sample % len(FORMATS)],
        "language": locale, "source": "catalogued synthetic role boundary", "layout": role,
        "expected": None, "kind": "role_boundary", "rationale": role, "scope_evidence": role,
        "possible_leaves": [leaf], "input": {"name": name, "description": body, "attributes": attributes},
        "chosen_leaf": leaf, "should_refer": should_refer,
    }


def build(catalog, selected, signs, seed):
    cases = []

    def add(leaf, locale, name, body, attributes, role, should_refer):
        cases.append(fixture(leaf, locale, name, body, attributes, role, len(cases), should_refer, seed))

    for leaf, locale in selected:
        caption = catalog.nodes[leaf][locale]
        marker, material, adhesive, cover, whole, sign, replacement = TEXT[locale]
        add(leaf, locale, f"{marker} {caption}", f"{caption}. {sign}", {material: adhesive},
            "printed reference with physical label material", True)
        add(leaf, locale, caption, f"{caption}. {whole}", {"SpecificationHeader": f"{marker} {caption}"},
            "complete product ships with a separate label", False)
        add(leaf, locale, f"{cover} {caption}", f"{cover} {caption}. {replacement}", {},
            "separately ordered replacement part names a host", True)
    for leaf, locale in signs:
        caption = catalog.nodes[leaf][locale]
        marker, material, adhesive, _, _, sign, _ = TEXT[locale]
        add(leaf, locale, f"{marker} {caption}", f"{caption}. {sign}", {material: adhesive},
            "legitimate exact signage class", False)
    return cases


def measure(catalog, cases, role):
    rejected, measured = Counter(), []
    with TemporaryDirectory(dir=FOLDER, prefix="sold-subject-boundaries-") as directory:
        for source, normalized in parse_batch(cases, catalog, iter_file_products, Path(directory), rejected):
            evidence, chosen = normalized["evidence"], source["chosen_leaf"]
            recovery = confidence_evidence(evidence, terms)
            observed = role.measure(evidence, recovery, chosen)
            measured.append({**normalized, "chosen_leaf": chosen, "required": source["should_refer"],
                             "referred": bool(observed[0] or observed[1]), "features": observed})
    if len(measured) != len(cases):
        raise ValueError(f"Boundary fixtures lost a required supplier cue: {dict(rejected)}")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    sys.path.append(str(SOURCE_TASK / "tools"))
    _, _, catalog, _, _, _ = load_reference("cpu")
    held_out = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    excluded = {family_id for panel in config["excluded_panels"] for case in rows(panel)
                for kind, family_id in split_keys(case) if kind == "family"}
    available = held_out - excluded
    selected, used = host_groups(catalog, available, config["per_language"], config["seed"])
    signs = config["signage_anchors"]
    if any(path not in catalog.leaves or family(path) not in available or not path.startswith(SIGN_SECTION + "/")
           for path, _ in signs):
        raise ValueError("The signage controls require valid isolated signage families")
    cases = build(catalog, selected, signs, config["seed"])
    sign_families = {family(path) for path, _ in signs}
    if sign_families & used:
        raise ValueError("A signage control duplicates a host family")
    observed = measure(catalog, cases, SoldSubjectEvidence(catalog, terms))
    reports = defaultdict(Counter)
    for row in observed:
        reports[row["scope_evidence"]].update({"records": 1, "required": row["required"],
                                              "referred": row["referred"], "correct": row["required"] == row["referred"]})
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "catalog": catalog.version, "families": len(used | sign_families), "records": len(observed),
        "languages": Counter(row["fixture_language"] for row in observed),
        "formats": Counter(row["format"] for row in observed), "reports": reports,
        "errors": [row for row in observed if row["required"] != row["referred"]][:15],
        "panel": persist(output.with_suffix(".jsonl.gz"), observed), "training_eligible": False,
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Checked exact sold-role guard boundaries through native supplier formats",
                   hill_metrics={"independent boundary families": len(used | sign_families), "fixtures": len(observed)},
                   device="cpu", provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
