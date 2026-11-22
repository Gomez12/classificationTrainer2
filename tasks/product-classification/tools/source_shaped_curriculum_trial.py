"""Generate source-shaped synthetic catalog training and evaluation fixtures."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from catalog_breadth_data import COPY, Catalog, eligible_groups, paraphrase, registered_families
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from native_review import registered_native_annotations


SPLITS = ("development", "confirmation", "train")
PHRASE = {
    "nl-NL": ("Levering betreft", "Uitvoering", "Artikeltype", "Geschikt voor", "Bestelregel"),
    "fr": ("Article fourni", "Variante", "Type de produit", "Compatible avec", "Article à commander"),
    "en": ("Item supplied", "Variant", "Product type", "Compatible with", "Stock order item"),
    "de": ("Lieferumfang", "Ausführung", "Produktart", "Passend für", "Bestellposition"),
}
FORMATS = {"nl-NL": ("zip", "legacy-xml", "xml", "xlsx"), "fr": ("xml", "xml", "xml", "json"),
           "en": ("xml", "xml", "legacy-xml", "json"), "de": ("xml", "legacy-xml", "json", "zip")}
GENERATED = "source-shaped-scale-v2"
ADJACENT = {"nl-NL": "Andere bestelregel", "en": "Other order line",
            "fr": "Autre ligne de commande", "de": "Andere Bestellposition"}


def pick_families(pool, priorities, quota, random, excluded):
    ordered = {}
    for branch, families in sorted(pool.items()):
        entries = sorted(set(families) - excluded)
        random.shuffle(entries)
        entries.sort(key=lambda family: family in priorities, reverse=True)
        ordered[branch] = iter(entries)
    selections = []
    while len(selections) < quota:
        before = len(selections)
        for branch, entries in ordered.items():
            if (family := next(entries, None)) is not None:
                selections.append((branch, family))
                if len(selections) == quota:
                    break
        if len(selections) == before:
            break
    return selections


def evaluation_families():
    paths = (TASK / "datasets/checkdata").rglob("*.jsonl")
    rows = [row for path in paths if "replay" not in path.stem for row in read_jsonl(path)]
    rows.extend(registered_native_annotations(TASK))
    excluded = {row["expected"].rsplit("/", 1)[0] for row in rows
                if isinstance(row.get("expected"), str) and row["expected"].count("/") == 3}
    excluded.update(row["catalog_family"] for row in rows if row.get("catalog_family"))
    excluded.update(family for row in rows for family in row.get("catalog_families", []))
    return excluded


def locale_choice(locales, observed, random):
    weights = [max(3, round(100 * observed.get(locale, 0) / sum(observed.values()))) for locale in locales]
    return random.choices(locales, weights=weights, k=1)[0]


def build_example(catalog, split, branch, family, leaf, locale, sample, form, random):
    supplied, variant_name, type_name, compatible, placeholder = PHRASE[locale]
    label = catalog.nodes[leaf][locale]
    parent = catalog.nodes[family][locale]
    caption, comma, qualifier = label.partition(",")
    modifier = qualifier.strip() if comma else ""
    name = paraphrase(caption if modifier else label, locale)
    sibling_labels = sorted({catalog.nodes[other][locale] for other in sample
                             if other != leaf and catalog.nodes[other][locale] != label})
    related = random.choice(sibling_labels) if sibling_labels else parent
    sequence = random.randrange(1001, 9999)
    attrs = {type_name: parent}
    if modifier:
        attrs[variant_name] = paraphrase(modifier, locale)
    is_negative = form % 8 == 6
    style = "title_and_variant_fields"
    if is_negative:
        name, description = placeholder, COPY[locale][3]
        attrs = {compatible: paraphrase(label, locale)}
        style = "compatibility_only"
    elif split == "train":
        description = f"{supplied}: {name}."
        if form % 4 == 1:
            name = name.upper()
        if form % 4 == 2:
            attrs[ADJACENT[locale]] = related
            style = "sibling_order_line"
        if form % 4 == 3:
            name = f"{name} [{sequence}]"
    else:
        description = f"{supplied}: {name}. {type_name}: {parent}."
        name = f"{placeholder} {sequence}"
        style = "identity_in_description"
        if form % 4 == 1:
            attrs[ADJACENT[locale]] = related
            style = "description_with_other_order_line"
        elif form % 4 == 2:
            description = f"{name} / {paraphrase(label, locale)}"
            style = "noisy_description"
        elif form % 4 == 3:
            attrs[ADJACENT[locale]] = related
            name = " / ".join(reversed(name.split(" ", 1)))
    identity = f"SYN-SCALE2-{split[:3].upper()}-{form + 1:05}"
    evidence = json.dumps((name, description, attrs), sort_keys=True, ensure_ascii=False)
    return {
        "id": identity, "group": family, "catalog_family": family,
        "format": random.choice(FORMATS[locale]), "language": locale,
        "segment": catalog.nodes[branch]["nl-NL"], "source_profile": "dirtyinput-aggregate-formats",
        "expected": None if is_negative else leaf, "label_status": "synthetic",
        "evidence_case": style, "evidence_key": sha256(evidence.encode()).hexdigest(),
        "input": {"ProductId": identity, "Language": locale, "name": name,
                  "description": description, "attributes": attrs},
        "rationale": ("The supplied product is unidentified. The named category is a compatibility reference."
                      if is_negative else "The article identity and variant were authored from one unambiguous localized catalog leaf."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    run = spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    start = monotonic()
    result = {"round": run, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "running",
              "started_at": now(), "device": "cpu", "release_eligible": False, "synthetic_inventory": {}}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{run:02}.json", result)
        page(report, archive, result)

    publish("Loading the pinned catalog and independent family exclusions")
    controls = spec["curriculum"]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("Reference release changed")
    catalog_path = bundle / manifest["catalog"]["path"]
    catalog = Catalog(catalog_path)
    if catalog.version != spec["catalog_version"]:
        raise ValueError("Catalog version changed")
    past = archive["rounds"][controls["evidence_round"] - 1]["source_pool_evidence"]
    private = past["private_candidates"]
    raw = ROOT / private["path"]
    if not raw.resolve().is_relative_to(folder) or digest(raw) != private["sha256"]:
        raise ValueError("Evidence inventory changed")
    priorities, observed = set(), Counter()
    for code, stats in archive["rounds"][0]["source_pool_evidence"]["languages"].items():
        observed[{"nl": "nl-NL", "und": "nl-NL"}.get(code, code)] += stats["groups"]
    with gzip.open(raw, "rt", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["specificity"] in controls["family_priority_routes"]:
                priorities.add(row["leaf"].rsplit("/", 1)[0])
    external = registered_families({}) | evaluation_families()
    protected = evaluation_families()
    groups = eligible_groups(catalog, protected)
    random = Random(spec["sample_seed"])
    choices = {}
    assigned = set()
    for split in SPLITS:
        excluded = (protected if split == "train" else external) | assigned
        choices[split] = pick_families(groups, priorities, controls["quotas"][split], random, excluded)
        if len(choices[split]) != controls["quotas"][split]:
            raise ValueError(f"Only {len(choices[split])} families available for the {split} quota")
        assigned.update(family for _, family in choices[split])
    by_family = defaultdict(set)
    for key in catalog.leaves:
        by_family[key.rsplit("/", 1)[0]].add(key)
    output = folder / f"source-shaped-curriculum-{run:02}"
    output.mkdir()
    datasets = {}
    for split, families in choices.items():
        rows = datasets[split] = []
        for branch, family in families:
            options = groups[branch][family]
            leaf, languages = random.choice(options)
            locale = locale_choice(languages, observed, random) if split == "train" else languages[len(rows) % len(languages)]
            rows.append(build_example(catalog, split, branch, family, leaf, locale, by_family[family], len(rows), random))
    validate_split_groups(datasets, lambda row: (row["group"], row["evidence_key"]))
    seen = set()
    parse = reader(bundle, "source_shaped_scale_runtime")
    for split, rows in datasets.items():
        if monotonic() >= args.deadline - 20 or not rows:
            raise TimeoutError("Insufficient time to publish the verified curriculum")
        exclusions = protected if split == "train" else external
        if any(row["group"] in exclusions for row in rows):
            raise ValueError("Could not meet the group quotas with previously unseen catalog families")
        for row in rows:
            key = row["evidence_key"]
            if key in seen:
                raise ValueError("Synthetic evidence identity appears more than once")
            seen.add(key)
        with TemporaryDirectory(dir=folder) as fixtures:
            parsed = supplier_products(rows, Path(fixtures), parse)
            if any(not product.evidence for product in parsed.values()):
                raise ValueError("The sealed runtime lost synthetic article evidence")
        path = output / f"{GENERATED}-{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        details = {
            "dataset_id": path.stem, "split": split, "version": "1.0.0", "records": len(rows), "groups": len(rows),
            "families": len(rows), "branches": len({row["segment"] for row in rows}),
            "positives": sum(row["expected"] is not None for row in rows), "verified_parsing": len(parsed),
            "catalog_version": catalog.version, "catalog_sha256": digest(catalog_path),
            "seed": spec["sample_seed"], "sha256": digest(path), "path": path.relative_to(ROOT).as_posix(),
            "evidence_scan_sha256": private["sha256"], "prioritized_families": sum(row["group"] in priorities for row in rows),
            "excluded_preexisting_families": len(exclusions),
            "prior_training_families": sum(row["group"] in external - protected for row in rows),
            "languages": dict(Counter(row["language"] for row in rows)),
            "formats": dict(Counter(row["format"] for row in rows)),
            "origin": "Official catalog and aggregate format, language and candidate-family frequency. No raw product text.",
            "limitations": "Templated synthetic cases. No claims about accuracy on unseen supplier articles.",
        }
        descriptor = path.with_suffix(".manifest.json")
        write_json(descriptor, details)
        result["synthetic_inventory"][split] = {**details, "manifest_sha256": digest(descriptor)}
        publish(f"Verified the {split} articles through the sealed parser")
    result["status"] = "completed"
    result["seconds"] = round(monotonic() - start, 3)
    publish("Separate training, development and confirmation fixtures verified")


if __name__ == "__main__":
    main()
