"""Audit sibling corrections for source training labels using explicit product facts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from catalog_breadth_data import Catalog
from catalog_qualifier_guard import CatalogQualifierGuard, declared_qualifiers, incompatible
from declared_variant import VARIANT_FIELDS, variant_signature
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from source_training_receipt_trial import checked_asset
from typed_standard_gate import TRAIT_FIELDS


ATTRIBUTE_FIELDS = VARIANT_FIELDS | TRAIT_FIELDS | {
    "oppervlaktebescherming", "matière première", "usininage", "materiaal/kwaliteit",
    "matériau/qualité", "verpakking", "met beugel", "montage", "head type",
    "grootte", "key width", "kleur", "hoogte", "vorm", "kleurtype",
}


def tokens(value):
    return set(variant_signature(value) or ())


def product_facts(evidence):
    names, descriptions, attributes = set(), set(), set()
    for field in evidence.split(" | "):
        key, sep, value = field.partition(": ")
        if not sep:
            continue
        key = key.strip().casefold()
        if key in TITLE_FIELDS:
            names.update(tokens(value))
        elif key in DESCRIPTION_FIELDS:
            descriptions.update(tokens(value[:180]))
        elif key in ATTRIBUTE_FIELDS and len(value) <= 75:
            attributes.update(tokens(value))
    return names, descriptions, attributes


def difference(original, alternative, evidence, profile, old_profile, guard, lexical_only):
    title, detail, attributes = evidence
    if any(field in profile and incompatible(field, val, profile[field]) for field, val in guard.items()):
        return None
    verified = sum(key in guard and old_profile.get(key) != value and guard[key] == value for key, value in profile.items())
    best_extra = 0
    for locale in ("nl-NL", "en", "fr", "de"):
        seed = tokens(original.get(locale, ""))
        new = tokens(alternative.get(locale, ""))
        if not seed or not seed <= new:
            continue
        extra = new - seed
        if not extra or not extra <= (title | detail | attributes):
            continue
        if not extra & attributes and not extra <= detail & title:
            continue
        best_extra = max(best_extra, len(extra))
    if best_extra and (verified or lexical_only):
        return verified, best_extra
    return None


def proposed_variant(path, evidence, catalog, guard, siblings, lexical_only):
    profile = guard.profile(path)
    facts = product_facts(evidence)
    explicit = declared_qualifiers(evidence)
    initial = catalog.nodes[path]
    proposals = {}
    for leaf in siblings[path.rsplit("/", 1)[0]]:
        if leaf == path:
            continue
        rank = difference(initial, catalog.nodes[leaf], facts, guard.profile(leaf), profile, explicit, lexical_only)
        if rank is not None:
            proposals[leaf] = rank
    if not proposals:
        return path
    highest = max(proposals.values())
    alternatives = [leaf for leaf, rank in proposals.items() if rank == highest]
    return alternatives[0] if len(alternatives) == 1 else path


def measure(counter, predicted, original, expected):
    counter["records"] += 1
    counter["changed"] += original != predicted
    counter["exact"] += predicted == expected
    counter["unresolved"] += expected is None
    if expected:
        counter["exact_available"] += 1
        counter["recovered"] += original != expected and predicted == expected
        counter["lost"] += original == expected and predicted != expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    controls = spec["source_variant"]
    prior = progress["rounds"][controls["receipt_round"] - 1]
    if prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("Complete the independent calibration review first")
    receipt = prior["natural_training_receipt"]["local_receipt"]
    if receipt["sha256"] != controls["receipt_sha256"]:
        raise ValueError("The calibration receipt changed")
    saved = checked_asset(folder, receipt)
    original = checked_asset(folder, saved["sample"])
    cases = {item["group"]: item for item in original["rows"]}
    data = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    if digest(data) != controls["catalog_sha256"]:
        raise ValueError("The official catalog snapshot changed")
    catalog = Catalog(data)
    families = defaultdict(list)
    for leaf in catalog.leaves:
        families[leaf.rsplit("/", 1)[0]].append(leaf)
    guard = CatalogQualifierGuard(catalog)
    scores = defaultdict(Counter)
    routes = defaultdict(lambda: defaultdict(Counter))
    for row in saved["records"]:
        source = cases.pop(row["group"])
        evidence, seed, expected = source["evidence"], row["proposed_label"], row["label"]
        if sha256(evidence.encode()).hexdigest() != row["evidence_sha256"]:
            raise ValueError("The source example differs from the reviewed normalized text")
        options = {"raw_proposal": seed,
                   "explicit_product_attributes": proposed_variant(seed, evidence, catalog, guard, families, False),
                   "corroborated_label_terms": proposed_variant(seed, evidence, catalog, guard, families, True)}
        for name, option in options.items():
            measure(scores[name], option, seed, expected)
            measure(routes[row["proposal_route"]][name], option, seed, expected)
        if any(option != seed for option in options.values()):
            print(json.dumps({"group_sha256": row["group"], "old": seed, "expected": expected, "options": options}), flush=True)
    if cases:
        raise ValueError("Some reviewed cases were lost in the variant audit")
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {}, "updated_at": now(),
              "status": "measured", "device": "cpu", "release_eligible": False,
              "phase": "Measured matched proposal refinement on training-pool calibration",
              "native_label_variants": {"totals": scores, "by_route": routes,
                                        "scope": "Development calibration on labelled training-pool records"}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progress, result)


if __name__ == "__main__":
    main()
