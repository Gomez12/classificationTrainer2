"""Freeze supplier-shaped cases with catalog identity spread across evidence fields."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_review, order
from breadth_ingestion import expected_cues, write_fixture
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


SPECIFICATION_FIELD = {
    "nl-NL": "Uitvoering volgens bestelregel",
    "en": "Ordered specification",
    "fr": "Caractéristique de la version commandée",
    "de": "Merkmal der bestellten Ausführung",
}


def supported_templates(catalog, descriptor, protected):
    captions = defaultdict(set)
    siblings = defaultdict(dict)
    for leaf in catalog.leaves:
        family = leaf.rpartition("/")[0]
        for language, label in catalog.nodes[leaf].items():
            captions[language, folding(label)].add(leaf)
            if family in protected:
                siblings[family, language][folding(label)] = leaf
    exact, review = [], []
    for row in normalized_rows(descriptor):
        leaf, family, lang = row["expected"], row["group"], row["fixture_language"]
        if not leaf or family not in protected:
            continue
        label = catalog.nodes[leaf].get(lang)
        if not label:
            continue
        head, delimiter, detail = label.partition(", ")
        if not delimiter and len(label.split()) >= 3:
            head, detail = label.split(maxsplit=1)
        if len(siblings[family, lang]) >= 2:
            review.append(row)
        if (folding(head) and folding(detail) and head != detail
                and captions[lang, folding(label)] == {leaf}):
            exact.append({**row, "product_type": head, "product_detail": detail})
    return exact, review, siblings


def author(catalog, exact, review, siblings, split, limits, seed, occupied):
    controls = diversity_order(review, limits["review"], seed + 1, excluded=occupied)
    occupied.update(row["group"] for row in controls)
    selected = diversity_order(exact, limits["exact"], seed, excluded=occupied)
    occupied.update(row["group"] for row in selected)
    if len(controls) != limits["review"] or len(selected) != limits["exact"]:
        raise ValueError(f"The protected inventory cannot support {split}")
    cases = []
    for index, row in enumerate(selected + controls, 1):
        family, lang = row["group"], row["fixture_language"]
        if index <= len(selected):
            label, detail = row["product_type"], row["product_detail"]
            specification = SPECIFICATION_FIELD[lang]
            fields = {"name": label, "description": WORDS[lang][4], "attributes": {specification: detail}}
            if index % 2:
                fields["description"] += f". {specification}: {detail}."
                fields["attributes"] = {}
                style = "title_and_order_description"
            else:
                style = "title_and_order_property"
            result = {"group": family, "expected": row["expected"], "language": lang, "input": fields,
                      "kind": "exact", "scope_evidence": style, "required_cues": [label, detail],
                      "rationale": "The product type and ordered specification identify one exact local catalog caption."}
        else:
            choices = sorted(siblings[family, lang].values(), key=lambda leaf: order(seed, leaf))[:2]
            result = make_review(catalog, family, choices, lang, index % 12, index)
            result["scope_evidence"] = "unselected_variant"
        cases.append({**result, "id": f"split-catalog-{split}-{index:04}", "source": row["source"],
                      "layout": "supplier product fields", "format": row["format"]})
    return cases


def physical_rows(cases, catalog, reader, folder):
    batches = defaultdict(list)
    for case in cases:
        batches[case["format"], case["language"]].append(case)
    for (format_name, locale), examples in batches.items():
        source = write_fixture(examples, folder, format_name, locale)
        definitions = {case["id"]: case for case in examples}
        seen = set()
        for product in reader(source, source.suffix.lower()):
            case = definitions.get(product.product_id)
            if product.reason or case is None or product.product_id in seen:
                raise ValueError("A supplier reader lost or repeated a fixture identity")
            seen.add(product.product_id)
            evidence = f" {folding(product.evidence)} "
            if case["expected"]:
                retained = all(f" {folding(cue)} " in evidence for cue in case["required_cues"])
            else:
                retained = expected_cues(catalog, case, product)
            if not retained:
                raise ValueError(f"A supplier reader lost required product evidence on {case['id']}")
            normalized = {k: case[k] for k in ("id", "group", "expected", "format", "kind", "source",
                                               "layout", "scope_evidence", "rationale")}
            yield {**normalized, "evidence": product.evidence, "language": product.language,
                   "fixture_language": locale, "possible_leaves": case.get("possible_leaves", []),
                   "cues_preserved": True}
        if seen != definitions.keys():
            raise ValueError("A physical product batch was incomplete")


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
    guard = set(read_json(ROOT / config["guard"])["family_ids"])
    old = {row["group"] for descriptor in config["exclude"] for row in normalized_rows(descriptor)}
    allowed = guard - old
    exact, review, siblings = supported_templates(catalog, config["pool"], allowed)
    weighted = WeightedIndex(catalog, terms)
    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    prefix = FOLDER / config["id"]
    occupied, reports = set(), {}
    for offset, (name, limits) in enumerate(config["splits"].items()):
        cases = author(catalog, exact, review, siblings, name, limits, config["seed"] + offset * 10, occupied)
        with TemporaryDirectory(dir=FOLDER, prefix=f"split-catalog-{name}-") as scratch:
            rows = list(physical_rows(cases, catalog, iter_file_products, Path(scratch)))
        verify_panel_exposure({row["id"]: row for row in rows}, verify_checkpoint(config["checkpoint"]))
        menus, metrics = [], defaultdict(Counter)
        for row in rows:
            if monotonic() >= stop:
                raise TimeoutError("The complete retrieval benchmark exceeded its experimental bound")
            views = menu_views(weighted, row, terms, evidence_terms)
            menu = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
            record_measure(metrics["all"], menu, menu, row["expected"])
            record_measure(metrics[row["scope_evidence"]], menu, menu, row["expected"])
            menus.append({"id": row["id"], "menus": {"fused_eight": menu}})
        reports[name] = {
            "panel": persist(prefix.with_name(f"{prefix.name}-{name}-evidence.jsonl.gz"), rows),
            "menus": persist(prefix.with_name(f"{prefix.name}-{name}-menus.jsonl.gz"), menus),
            "fixtures": persist(prefix.with_name(f"{prefix.name}-{name}-fixtures.jsonl.gz"), cases),
            "metrics": metrics, "formats": Counter(r["format"] for r in rows),
            "languages": Counter(r["fixture_language"] for r in rows),
        }
        update_current(phase=f"Verified count and evidence across {len(rows)} {name} groups",
                       hill_metrics={f"{name} families": len(rows)}, device="cpu")
    output = prefix.with_suffix(".json")
    write_json(output, {"panels": reports, "families": len(occupied), "training_eligible": False,
                        "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
                        "seconds": monotonic() - started})
    update_current(phase="Froze distinct supplier-shaped search development and confirmation panels",
                   breadth_datasets={"protected families": len(occupied)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
