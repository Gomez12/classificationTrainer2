"""Freeze protected products with separately identified device and sold-variant evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from hill_split_evidence_benchmark import physical_rows, supported_templates
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


HOST_FIELDS = {"nl-NL": "Passend op model", "en": "Fits on model", "fr": "Modèles compatibles", "de": "Passend für Modell"}
CONTEXT_TEXT = {
    "nl-NL": ("Geschikt voor toestel {host}.", "Alternatieve levering, apart te bestellen: {alternative}."),
    "en": ("Fits equipment model {host}.", "Alternative article, ordered separately: {alternative}."),
    "fr": ("Convient au modèle {host}.", "Version proposée séparément : {alternative}."),
    "de": ("Geeignet für Modell {host}.", "Alternative Ausführung, separat lieferbar: {alternative}."),
}
ASSORTMENT_TEXT = {
    "nl-NL": "Afzonderlijk artikel uit het assortiment, niet inbegrepen: {alternative}.",
    "en": "Separate article in the range, excluded from this delivery: {alternative}.",
    "fr": "Autre article du catalogue, non compris dans la livraison : {alternative}.",
    "de": "Separater Sortimentsartikel, nicht im Lieferumfang: {alternative}.",
}


def peers(siblings, row):
    entries = siblings[row["group"], row["fixture_language"]]
    return [leaf for leaf in entries.values() if leaf != row["expected"]]


def exact_fixture(catalog, row, alternative, mode, identity, ordinal):
    leaf, locale = row["expected"], row["fixture_language"]
    supplied, variant, _, _, unit, _, _, _, _ = WORDS[locale]
    host = f"NX-{200 + ordinal % 137}"
    equipment, contrast = CONTEXT_TEXT[locale]
    if "related_alternatives" in row:
        contrast = ASSORTMENT_TEXT[locale]
    other = catalog.nodes[alternative][locale]
    description = contrast.format(alternative=other)
    full = catalog.nodes[leaf][locale]
    attributes = {}
    if mode == "dedicated device field":
        title, required = full, [full, host, other]
        attributes[HOST_FIELDS[locale]] = host
    elif mode == "prose device reference":
        title, required = full, [full, host, other]
        description = f"{equipment.format(host=host)} {description} {unit}."
    elif mode == "ordered variant plus context":
        title, detail = row["product_type"], row["product_detail"]
        attributes[variant] = detail
        description = f"{equipment.format(host=host)} {description}"
        required = [title, detail, host, other]
    else:
        title, required = row["product_type"], [full, host, other]
        attributes[supplied] = full
        attributes[HOST_FIELDS[locale]] = host
    layout = "separate assortment article" if "related_alternatives" in row else mode
    return {"id": identity, "group": row["group"], "expected": leaf, "language": locale,
            "input": {"name": title, "description": description, "attributes": attributes},
            "source": row.get("source", f"synthetic {row.get('layout', row['format'])}"), "format": row["format"],
            "layout": row.get("layout", "supplier product fields"), "kind": "exact", "required_cues": required,
            "scope_evidence": layout, "required_distractors": [alternative],
            "rationale": "Independent evidence describes the delivered catalog variant. The device and separate alternative are contextual."}


MODES = ("dedicated device field", "prose device reference", "ordered variant plus context", "explicit separate sold identity")


def choose_cases(exact, reviews, occupied, quotas, seed, fresh=()):
    selected = {"exact": [], "review": []}
    for number, (kind, pool) in enumerate((("review", reviews), ("exact", exact))):
        group_rows = [row for row in pool if row["group"] in fresh]
        chosen = diversity_order(group_rows, quotas.get("fresh_" + kind, 0), seed + number, excluded=occupied)
        if len(chosen) != quotas.get("fresh_" + kind, 0):
            raise ValueError(f"The independently unmeasured inventory cannot fill its {kind} quota")
        selected[kind].extend(chosen)
        occupied.update(row["group"] for row in chosen)
    for number, (kind, pool) in enumerate((("review", reviews), ("exact", exact))):
        full = quotas[kind] - len(selected[kind])
        chosen = diversity_order(pool, full, seed + number + 7, excluded=occupied)
        if len(chosen) != full:
            raise ValueError(f"The protected catalog inventory cannot fill its {kind} quota")
        selected[kind].extend(chosen)
        occupied.update(row["group"] for row in chosen)
    return selected


def author(catalog, siblings, chosen, split, seed):
    cases = []
    for i, row in enumerate(chosen["exact"], 1):
        alternatives = row.get("related_alternatives") or peers(siblings, row)
        leaf = min(alternatives, key=lambda path: order(seed, f"{row['id']}|{path}"))
        modes = MODES[:2] if "related_alternatives" in row else MODES
        cases.append(exact_fixture(catalog, row, leaf, modes[i % len(modes)], f"context-{split}-exact-{i:04}", i))
    for i, row in enumerate(chosen["review"], 1):
        family, locale = row["group"], row["fixture_language"]
        leaves = list(siblings[family, locale].values())
        pair = sorted(leaves, key=lambda leaf: order(seed + 5, leaf))[:2]
        case = make_review(catalog, family, pair, locale, i % 12, i)
        case["input"]["attributes"][HOST_FIELDS[locale]] = f"NX-{100 + i}"
        cases.append({**case, "id": f"context-{split}-review-{i:04}", "format": row["format"],
                      "source": row.get("source", f"synthetic {row['format']}"),
                      "scope_evidence": "unselected variant with device context"})
    return cases


def fresh_full_captions(catalog, pool, fresh, occupied):
    captions, relatives = defaultdict(set), defaultdict(list)
    prefix = lambda leaf: leaf.rpartition("/")[0].rpartition("/")[0]
    for leaf in catalog.leaves:
        for locale, caption in catalog.nodes[leaf].items():
            key = folding(caption)
            captions[locale, key].add(leaf)
            relatives[prefix(leaf), locale].append((leaf, key))
    for row in normalized_rows(pool):
        leaf, locale = row["expected"], row["fixture_language"]
        if not leaf or row["group"] not in fresh or row["group"] in occupied:
            continue
        label = folding(catalog.nodes[leaf][locale])
        if captions[locale, label] != {leaf}:
            continue
        similar = [(len(set(other.split()) & set(label.split())), path)
                   for path, other in relatives[prefix(leaf), locale] if path != leaf and other != label]
        if similar:
            ordered = sorted(similar, key=lambda item: (-item[0], item[1]))
            yield {**row, "related_alternatives": [related for _, related in ordered[:3]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guarded = set(read_json(ROOT / config["guard"])["family_ids"])
    historical = {row["group"] for descriptor in config["prior_boards"] for row in normalized_rows(descriptor)}
    fresh = guarded - historical
    exact, controls, siblings = supported_templates(catalog, config["pool"], guarded)
    positive = [row for row in exact if peers(siblings, row) and any(c.isalpha() for c in row["product_detail"])]
    positive.extend(fresh_full_captions(catalog, config["pool"], fresh, {row["group"] for row in positive}))
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    checkpoint = verify_checkpoint(config["checkpoint"])
    used, reports = set(), {}
    for offset, (part, quotas) in enumerate(config["splits"].items()):
        seed = config["seed"] + offset * 13
        cases = author(catalog, siblings, choose_cases(positive, controls, used, quotas, seed, fresh), part, seed)
        with TemporaryDirectory(dir=FOLDER, prefix=f"context-{part}-") as scratch:
            rows = list(physical_rows(cases, catalog, iter_file_products, Path(scratch)))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        archives, stats = [], defaultdict(Counter)
        counter_by_id = {case["id"]: case.get("required_distractors", []) for case in cases}
        for row in rows:
            if monotonic() >= stop:
                raise TimeoutError("The protected context benchmark did not reach its fixed breadth")
            views = menu_views(weighted, row, terms, evidence_terms)
            menu = candidate_menus(row, views, lexical, role, product_fields)["fused_eight"]
            for name in ("all", row["scope_evidence"]):
                record_measure(stats[name], menu, menu, row["expected"])
                stats[name]["contrast_option_offered"] += any(x in menu for x in counter_by_id[row["id"]])
            archives.append({"id": row["id"], "menus": {"fused_eight": menu}})
        prefix = f"{config['id']}-{part}"
        reports[part] = {"panel": persist(FOLDER / f"{prefix}-evidence.jsonl.gz", rows),
                         "menus": persist(FOLDER / f"{prefix}-menus.jsonl.gz", archives),
                         "fixtures": persist(FOLDER / f"{prefix}-fixtures.jsonl.gz", cases),
                         "metrics": stats, "fresh_families": sum(row["group"] in fresh for row in rows),
                         "formats": Counter(row["format"] for row in rows),
                         "languages": Counter(row["fixture_language"] for row in rows)}
        update_current(phase=f"Froze {len(rows)} protected {part} contexts with verified sold identity and device semantics",
                       breadth_datasets={"protected groups so far": len(used)}, device="cpu")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"panels": reports, "families": len(used), "training_eligible": False,
                        "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
                        "serialized_role_shapes": config["role_profile"], "seconds": monotonic() - started})
    update_current(phase=f"Prepared {len(used)} protected distinct catalog families in two independent panels",
                   breadth_datasets={"protected groups": len(used)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
