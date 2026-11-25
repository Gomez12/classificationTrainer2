"""Build supplier-shaped role and variant stress data over the entire current catalog."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, make_review
from catalog_coverage import CatalogPaths, LOCALIZED, caption_text, source_profiles
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_split_evidence_benchmark import SPECIFICATION_FIELD, physical_rows
from teacher import FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


VERSION = "ezbase-current-all-leaf-role-v1"
FIELD_LABELS = {
    "nl-NL": ("Artikelgroep", "Afdeling", "Rubriek", "Alleen ter referentie, niet meegeleverd",
              "Geleverd artikel"),
    "en": ("Product group", "Department", "Section", "For reference only, not supplied",
           "Supplied item"),
    "fr": ("Groupe de produits", "Département", "Rubrique", "À titre de référence seulement, non fourni",
           "Article livré"),
    "de": ("Artikelgruppe", "Abteilung", "Rubrik", "Nur als Referenz, nicht mitgeliefert",
           "Gelieferter Artikel"),
}


def rank(seed, path):
    return sha256(f"{seed}|{path}".encode()).digest()


def select_profile(leaf, offset, direct, related, generic):
    family = leaf.rsplit("/", 1)[0]
    if leaf in direct:
        source, kind = direct[leaf], "observed exact category"
    elif family in related:
        source, kind = related[family], "observed related family"
    else:
        source, kind = generic, "observed format"
    choices = sorted(source, key=lambda row: (-row["groups"], row["source"], row["locale"]))
    return choices[offset % len(choices)], kind


def alternatives(by_family, by_section, catalogs, target, locale):
    family = target.rsplit("/", 1)[0]
    section = family.rsplit("/", 1)[0]
    main = caption_text(catalogs.paths[target][locale][-1])
    for candidates in (by_family[family], by_section[section], catalogs.paths):
        for other in candidates:
            if other != target and caption_text(catalogs.paths[other][locale][-1]) != main:
                return other
    raise ValueError("A product-role contrast needs a different catalog caption")


def authored(catalog, catalogs, scope, inventory, protected, seed):
    direct, related, generic = source_profiles(scope, inventory)
    if not generic:
        raise ValueError("No supplier file shapes can be justified by the input scope")
    by_family, by_section = defaultdict(list), defaultdict(list)
    for leaf in sorted(catalog.leaves, key=lambda path: rank(seed, path)):
        family = leaf.rsplit("/", 1)[0]
        by_family[family].append(leaf)
        by_section[family.rsplit("/", 1)[0]].append(leaf)
    for index, leaf in enumerate(catalogs.paths):
        family = leaf.rsplit("/", 1)[0]
        for variant in (0, 1):
            profile, basis = select_profile(leaf, index + variant, direct, related, generic)
            locale = profile["locale"]
            if variant and index % 8 == 0:
                locale = "de"
            signatures, ids = catalogs.distinct_path(leaf, locale)
            if ids != [leaf]:
                raise ValueError("Full multilingual catalog captions do not uniquely justify a synthetic label")
            branch, section, group, caption = signatures[locale]
            role_group, root, section_field, reference, supplied = FIELD_LABELS[locale]
            _, _, _, translation_field = LOCALIZED[locale]
            traits = {role_group: group, root: branch, section_field: section}
            extra = {f"{translation_field} ({lang})": " / ".join(labels) for lang, labels in signatures.items()
                     if lang != locale}
            required = [branch, section, group]
            item, separator, detail = caption.partition(", ")
            if variant:
                opposite = alternatives(by_family, by_section, catalogs, leaf, locale)
                other_caption = catalogs.paths[opposite][locale][-1]
                fields = {"name": group, "description": f"{reference}: {other_caption}. {supplied}: {caption}.",
                          "attributes": {**traits, **extra}}
                required.extend((other_caption, caption))
                style = "sold item after excluded reference"
            else:
                opposite = None
                fields = {"name": item if separator else caption, "description": WORDS[locale][4],
                          "attributes": {**traits, **extra}}
                if separator:
                    fields["attributes"][SPECIFICATION_FIELD[locale]] = detail
                    required.extend((item, detail))
                else:
                    required.append(caption)
                style = "sold title and optional ordered detail"
            yield {"id": f"{VERSION}-{index + 1:05d}-{variant + 1}", "group": family, "expected": leaf,
                   "kind": "exact", "language": locale, "input": fields, "required_cues": required,
                   "source": profile["source"], "format": profile["format"], "layout": style,
                   "scope_evidence": basis, "reference_path": signatures, "other_leaf": opposite,
                   "partition": "protected model evaluation" if family in protected else "catalog conformance",
                   "rationale": "The supplied item and separate category context identify a unique official path."}
    for ordinal, family in enumerate(sorted(protected)):
        if len(by_family[family]) < 2:
            continue
        left, *siblings = by_family[family]
        profile, basis = select_profile(left, ordinal, direct, related, generic)
        locale = profile["locale"]
        caption = caption_text(catalogs.paths[left][locale][-1])
        right = next((leaf for leaf in siblings if caption_text(catalogs.paths[leaf][locale][-1]) != caption), None)
        if right is None:
            continue
        sample = make_review(catalog, family, [left, right], locale, ordinal % 12, ordinal)
        yield {**sample, "id": f"{VERSION}-review-{ordinal + 1:05d}", "format": profile["format"],
               "layout": "two plausible variants without selection", "source": profile["source"], "scope_evidence": basis,
               "reference_path": None, "other_leaf": None, "partition": "protected model evaluation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    scope_path = ROOT / config["input_scope"]
    scope = read_json(scope_path)
    if scope["input_fingerprints"] != progress["input_fingerprints"]:
        raise ValueError("Synthetic source profiles do not match the hashed real supplier exports")
    sys.path[:0] = [str(RELEASE), str(SOURCE_TASK / "tools")]
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(ROOT / config["current_catalog"])
    if catalog.version != progress["catalog_refresh"]["version"]:
        raise ValueError("The stress probes must use the current official catalog")
    paths = CatalogPaths(catalog)
    protected = set(read_json(ROOT / config["guard"])["family_ids"])
    produced, normalized = [], []
    occurrence = Counter()
    formed, locales, origins, layouts = Counter(), Counter(), Counter(), Counter()
    identities, evidence = set(), {}
    cases = authored(catalog, paths, scope, progress["source_profile"], protected, config["seed"])
    while batch := list(islice(cases, 1200)):
        if monotonic() >= stop:
            raise TimeoutError("The full product-role inventory did not fit its bound")
        registered = {row["id"]: row for row in batch}
        with TemporaryDirectory(dir=FOLDER, prefix="catalog-role-supplier-files-") as directory:
            for row in physical_rows(batch, catalog, iter_file_products, Path(directory)):
                if row["id"] in identities:
                    raise ValueError("Duplicate product identity in the full catalog stress set")
                identities.add(row["id"])
                record = registered.pop(row["id"])
                leaf = row["expected"]
                if leaf:
                    signature = caption_text(row["evidence"])
                    if signature in evidence and evidence[signature] != leaf:
                        raise ValueError("Physically equivalent products have inconsistent exact labels")
                    evidence[signature] = leaf
                    occurrence[leaf] += 1
                normalized.append({**row, **{key: record[key] for key in ("partition", "other_leaf", "reference_path")}})
                produced.append(record)
                formed[row["format"]] += 1
                locales[row["fixture_language"]] += 1
                origins[row["scope_evidence"]] += 1
                layouts[row["layout"]] += 1
        if registered:
            raise ValueError("A complete batch did not round-trip")
        update_current(phase=f"Round-tripped {len(produced):,} catalog role probes through supplier readers",
                       hill_metrics={"supplier-shaped probes": len(produced), "distinct level-four leaves": len(occurrence)},
                       device="cpu")
    if occurrence.keys() != set(catalog.leaves) or set(occurrence.values()) != {2}:
        raise ValueError("The independent record types must cover every catalog leaf exactly twice")
    eligible = [row for row in normalized if row["partition"] == "protected model evaluation"]
    raw = persist(FOLDER / f"{VERSION}-raw.jsonl.gz", produced)
    all_rows = persist(FOLDER / f"{VERSION}-normalized.jsonl.gz", normalized)
    held = persist(FOLDER / f"{VERSION}-heldout.jsonl.gz", eligible)
    report = {"id": VERSION, "version": "1", "catalog": catalog.version, "counts": {
              "unique leaves": len(occurrence), "all exact probes": sum(occurrence.values()),
              "independent positive probes": sum(bool(row["expected"]) for row in eligible),
              "review probes": sum(not row["expected"] for row in eligible),
              "protected model families": len({row["group"] for row in eligible})},
              "formats": formed, "languages": locales, "source_basis": origins, "layouts": layouts,
              "training_eligible": False, "raw": raw, "normalized": all_rows, "independent": held,
              "source_scope": {"path": config["input_scope"], "sha256": digest(scope_path)},
              "guard": config["guard"], "seconds": monotonic() - started}
    result = FOLDER / f"{config['id']}.json"
    write_json(result, report)
    update_current(phase=f"Verified product-role fixtures for all {len(occurrence):,} current catalog leaves",
                   hill_metrics=report["counts"], provenance={"path": result.relative_to(ROOT).as_posix(),
                                                               "sha256": digest(result)}, device="cpu")


if __name__ == "__main__":
    main()
