"""Build a resumable million-case curriculum from input-supported catalog families."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_exact, make_review, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from golden_scale import PACKING, evidence_key, family_order, parse_batch
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, RELEASE_HASH, SOURCE_TASK, TASK, update_current
from training_evidence_identity import training_evidence_key
from training_scale_scope import family, inherited_reason, partition_guards


DATASET = "dirtyinput-grounded-training-million-v1"
BATCH = 2400
NOTES = {
    "nl-NL": (
        "De overige regels beschrijven de productreeks.",
        "De specificatie van het artikel hoort bij deze leveringsregel.",
        "Vermelde groepskenmerken gelden voor de reeks en kunnen per uitvoering verschillen.",
        "De bestelregel geeft de geselecteerde uitvoering aan.",
        "Algemene productinformatie wordt bij de reeks getoond.",
        "Volg voor productkenmerken de specificatie op artikelniveau.",
    ),
    "en": (
        "Other fields describe the product range.",
        "The item specification belongs to this order line.",
        "Range properties may differ between variants.",
        "The order line identifies the selected version.",
        "General information is shown at range level.",
        "The item-level specification gives the product characteristics.",
    ),
    "fr": (
        "Les autres champs décrivent la gamme.",
        "La fiche article correspond à cette ligne de commande.",
        "Les caractéristiques de la gamme peuvent varier selon la version.",
        "La ligne de commande indique la version sélectionnée.",
        "Les informations générales figurent au niveau de la gamme.",
        "Les caractéristiques du produit figurent dans la fiche article.",
    ),
    "de": (
        "Die weiteren Felder beschreiben die Produktreihe.",
        "Die Artikelspezifikation gehört zu dieser Bestellposition.",
        "Die Merkmale der Reihe können je nach Ausführung variieren.",
        "Die Bestellposition bestimmt die ausgewählte Ausführung.",
        "Allgemeine Angaben stehen auf Ebene der Produktreihe.",
        "Die Produktmerkmale stehen in der Artikelspezifikation.",
    ),
}


def catalog_scope(catalog, raw_scope, blocked):
    index = CaptionIndex(catalog)
    shape_by_family = defaultdict(dict)
    directly_observed = set()
    for anchor in raw_scope["anchors"]:
        leaf = anchor["leaf"]
        shape = (anchor["source"], anchor["language"])
        directly_observed.add((leaf, *shape))
        profiles = shape_by_family[family(leaf)]
        if shape not in profiles or anchor["scope_count"] > profiles[shape]["scope_count"]:
            profiles[shape] = anchor
    for leaf in catalog.leaves:
        group = family(leaf)
        if leaf in blocked:
            continue
        for (source, locale), profile in sorted(shape_by_family.get(group, {}).items()):
            label = folding(catalog.nodes[leaf].get(locale, ""))
            match = index.lookup.get(tuple(label.split()))
            if not match or match[0] != leaf or label == folding(catalog.nodes[group][locale]):
                continue
            origin = "observed catalog label" if (leaf, source, locale) in directly_observed else "catalog sibling in observed family"
            yield {**profile, "leaf": leaf, "origin": origin}


def variant_templates(catalog, anchors, seed, kind):
    related = defaultdict(list)
    for row in anchors:
        related[row["source"], row["language"], family(row["leaf"])].append(row)
    if kind == "review":
        candidates = []
        for rows in related.values():
            for position, left in enumerate(rows):
                for right in rows[position + 1:position + 4]:
                    candidates.append((left, right["leaf"]))
        ordered = list(family_order(candidates, seed, lambda item: family(item[0]["leaf"])))
    else:
        candidates = [(row, None) for row in anchors]
        ordered = list(family_order(candidates, seed, lambda item: family(item[0]["leaf"])))
    observed = [pair for pair in ordered if pair[0]["origin"] == "observed catalog label"]
    for variant in range(12 * 6 * 6):
        # Sample observed categories more frequently while keeping full family coverage.
        pool = observed if variant % 3 == 2 else ordered
        for index, (anchor, alternative) in enumerate(pool):
            leaf, locale = anchor["leaf"], anchor["language"]
            group = family(leaf)
            terms = WORDS[locale]
            layout = (variant // 6 + index) % 12
            note = NOTES[locale][(variant // 72 + index) % 6]
            placement = variant % 6
            if alternative:
                alternatives = (leaf, alternative) if layout % 2 else (alternative, leaf)
                row = make_review(catalog, group, alternatives, locale, layout, index)
            else:
                peers = related[anchor["source"], locale, group]
                neighbor = next((peer["leaf"] for peer in peers if peer["leaf"] != leaf), None)
                row = make_exact(catalog, leaf, locale, layout, index, neighbor)
            fields = row["input"]
            attributes = fields["attributes"]
            # Vary location and competing context without changing the ordered product.
            if placement == 0:
                fields["description"] = f"{note} {fields['description']}"
            elif placement == 1:
                fields["description"] = f"{fields['description']} {note}"
            elif placement == 2:
                attributes["SpecificationHeader"] = note
            elif placement == 3:
                attributes["SpecificationFooter"] = note
                attributes[terms[2]] = catalog.nodes[group][locale]
            elif placement == 4:
                fields["name"] = catalog.nodes[group][locale]
                fields["description"] = (
                    f"{fields['description']} {note}" if alternative else
                    f"{note} {terms[0]}: {catalog.nodes[leaf][locale]}."
                )
                attributes["SpecificationFooter"] = PACKING[locale][1]
            else:
                fields["name"] = f"{catalog.nodes[group][locale]} — {fields['name']}"
                attributes["SpecificationHeader"] = PACKING[locale][1]
                attributes["SpecificationFooter"] = note
                if anchor["lengths"].get("1000+", 0):
                    attributes[terms[3]] = " ".join(NOTES[locale])
            row.update(format=anchor["format"], layout=f"catalog evidence layout {layout + 1}",
                       source=anchor["source"], scope_evidence=anchor["origin"], split="train",
                       training_variant=f"{'review' if alternative else 'exact'}-{placement + 1}-{layout + 1}")
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=45)
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The protected input parser bundle changed")
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    protected, blocked, held_evidence = partition_guards(config, catalog)
    scope_path = ROOT / config["input_scope"]
    scope = read_json(scope_path)
    if protected != set(scope["protected_families"]) or blocked != set(scope["blocked_leaves"]):
        raise ValueError("Evaluation exclusions changed after the audited scope scan")
    anchors = list(catalog_scope(catalog, scope, blocked))
    allowed = {item["leaf"] for item in anchors}
    observed_leaves = {item["leaf"] for item in scope["anchors"]}
    source_formats = {item["format"] for item in anchors}
    limits = {"exact": config["exact_target"], "review": config["review_target"]}
    output = FOLDER / config["id"]
    output.mkdir(exist_ok=False)
    seen, seen_ids = set(), set()
    conflicts = set()
    counts, rejected, provenance, formats, languages, sources, variants = (Counter() for _ in range(7))
    attempted = Counter()
    families, leaves = set(), set()
    shards = []
    parents_checked = False

    strict = config.get("clean_resume", False)
    identity = training_evidence_key if strict else evidence_key
    supported_pairs = {(item["format"], item["language"]) for item in anchors}
    if strict:
        held_evidence = {identity(row) for evidence in config["evaluation_evidence"] for row in normalized_rows(evidence)}

    def add(row):
        key = identity(row)
        labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
        kind = "exact" if row["expected"] else "review"
        if row["group"] in protected or not labels or any(leaf not in allowed or family(leaf) != row["group"] for leaf in labels):
            raise ValueError("The training record contains a non-admissible catalog outcome")
        if key in held_evidence or key in seen or key in conflicts or row["id"] in seen_ids or counts[kind] >= limits[kind]:
            return False
        seen.add(key)
        seen_ids.add(row["id"])
        counts[kind] += 1
        provenance[row["scope_evidence"]] += 1
        formats[row["format"]] += 1
        languages[row["fixture_language"]] += 1
        sources[row.get("source", "retained earlier source-shaped training")] += 1
        variants[row["training_variant"]] += 1
        families.add(row["group"])
        if row["expected"]:
            leaves.add(row["expected"])
        return True

    previous_path = config.get("resume_receipt")
    previous = read_json(ROOT / previous_path) if previous_path else None
    scope_hash = digest(scope_path)
    if previous:
        if previous["scope_sha256"] != scope_hash or previous["seed"] != config["seed"]:
            raise ValueError("Cannot continue a different synthetic sample")
        attempted.update(previous["attempted"])
        rejected.update(previous["rejected"])
        parents_checked = previous["parents_checked"]
        if strict:
            measured = {}
            for saved in previous["shards"]:
                for row in normalized_rows(saved):
                    if (row["format"], row["fixture_language"]) not in supported_pairs:
                        continue
                    key = identity(row)
                    labels = (row["expected"], tuple(sorted(row["possible_leaves"])))
                    if measured.setdefault(key, labels) != labels:
                        conflicts.add(key)
            del measured
            rejected["conflicting_evidence_keys"] = len(conflicts)

            def clean(rows):
                for row in rows:
                    if (row["format"], row["fixture_language"]) not in supported_pairs:
                        rejected["unsupported_inherited_language_and_format"] += 1
                    elif add(row):
                        yield row
                    else:
                        rejected["strict_resume_evidence_rejection"] += 1

            for saved in previous["shards"]:
                before = counts.copy()
                part = persist(output / f"{len(shards) + 1:03d}-cleaned.jsonl.gz", clean(normalized_rows(saved)))
                part.update(exact=counts["exact"]-before["exact"], review_controls=counts["review"]-before["review"])
                shards.append(part)
                if len(shards) % 5 == 0:
                    update_current(phase=f"Retained {sum(counts.values()):,} cases under the stricter evidence check",
                                   breadth_datasets={"training records": sum(counts.values())}, device="cpu")
        else:
            shards.extend(previous["shards"])
            for saved in shards:
                for row in normalized_rows(saved):
                    if not add(row):
                        raise ValueError("The retained training shards contain duplicate or protected evidence")

    def rows():
        nonlocal parents_checked
        if config["reuse_parent"] and not parents_checked:
            for row in normalized_rows(config["parent"]):
                reason = inherited_reason(row, observed_leaves & allowed, source_formats, blocked, held_evidence, seen)
                if reason:
                    rejected[f"parent_{reason}"] += 1
                    continue
                row = {**row, "scope_evidence": "verified earlier curriculum",
                       "training_variant": row.get("training_variant", "retained source-shaped")}
                if add(row):
                    yield row
                else:
                    rejected["parent_repeated_or_full"] += 1
            parents_checked = True
        for kind, target in limits.items():
            draw = islice(variant_templates(catalog, anchors, config["seed"], kind), attempted[kind], None)
            while counts[kind] < target and monotonic() < stop:
                remaining = target - counts[kind]
                batch = list(islice(draw, min(BATCH, remaining + 40)))
                if not batch:
                    raise ValueError(f"Candidate templates exhausted at {counts[kind]:,} {kind} examples")
                for case in batch:
                    attempted[kind] += 1
                    case["id"] = f"{DATASET}-{kind}-{attempted[kind]:09d}"
                with TemporaryDirectory(dir=output, prefix="fixture-") as sandbox:
                    for raw, row in parse_batch(batch, catalog, iter_file_products, Path(sandbox), rejected):
                        row["training_variant"] = raw["training_variant"]
                        if add(row):
                            yield row
                        elif counts[kind] < target:
                            rejected["duplicate_or_protected_normalized_evidence"] += 1

    receipt = FOLDER / f"{config['id']}.json"

    def save(completed=False):
        report = {
            "id": DATASET, "records": sum(counts.values()), "exact": counts["exact"], "review_controls": counts["review"],
            "completed_targets": completed, "attempted": attempted, "rejected": rejected, "shards": shards,
            "scope_sha256": scope_hash, "seed": config["seed"], "parents_checked": parents_checked,
            "scope": config["input_scope"], "source_hashes": progress["input_fingerprints"],
            "protected_manifests": config["evaluation_manifests"], "family_ids": sorted(families),
            "families": len(families), "leaves": len(leaves), "admissible_leaves": len(allowed), "anchors": len(anchors),
            "formats": formats, "languages": languages, "sources": sources, "variants": variants,
            "label_provenance": provenance, "seconds": monotonic() - entry,
        }
        write_json(receipt, report)
        return report

    records = iter(rows())
    while batch := list(islice(records, config["shard_size"])):
        part = persist(output / f"{len(shards) + 1:03d}-train.jsonl.gz", batch)
        part.update(exact=sum(bool(row["expected"]) for row in batch), review_controls=sum(not row["expected"] for row in batch))
        shards.append(part)
        save()
        update_current(phase=f"Prepared {sum(counts.values()):,} training records",
                       breadth_datasets={"training records": sum(counts.values()), "catalog families": len(families),
                                         "durable shards": len(shards)}, device="cpu")
    finished = counts == limits
    report = save(finished)
    if config["publish"] and finished:
        version = config.get("publication_version", "1")
        dataset_id = f"{DATASET.rsplit('-v', 1)[0]}-v{version}"
        target = output / f"{dataset_id}.jsonl.gz"
        with target.open("xb") as stream:
            for part in shards:
                with (ROOT / part["path"]).open("rb") as source:
                    copyfileobj(source, stream)
        manifest = TASK / "datasets/syntheticdata" / f"{dataset_id}.manifest.json"
        document = {**report, "id": dataset_id, "version": version, "split": "train", "training_eligible": True,
                    "path": target.relative_to(ROOT).as_posix(), "sha256": digest(target),
                    "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
                    "parent_normalized": config["parent"], "fit_guard": config["fit_guard"],
                    "configuration": config["id"],
                    "limitations": [
                        "Synthetic evidence variants share catalog families. Metrics require separate benchmark outcomes.",
                        "Later fit schedules can sample across the complete merged archive or open individual shards.",
                        "Scope includes uniquely labeled siblings only inside observed product families."]}
        write_json(manifest, document)
        report = {**report, "manifest": manifest.relative_to(TASK).as_posix(), "manifest_sha256": digest(manifest)}
        write_json(receipt, report)
    update_current(phase=f"Verified {report['records']:,} source-grounded training records",
                   breadth_datasets={"training records": report["records"], "catalog families": report["families"],
                                     "durable shards": len(shards), "exact labels": counts["exact"],
                                     "review controls": counts["review"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
