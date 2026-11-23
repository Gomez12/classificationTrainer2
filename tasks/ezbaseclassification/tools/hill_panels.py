"""Freeze inputs and shortlists for protected synthetic and provisional supplier comparisons."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows, query_weights
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, INPUT, PROGRESS, RELEASE, SOURCE_TASK, update_current


def menu_views(index, record, terms, evidence_terms):
    text, language = record["evidence"], record["language"]
    _, exact = index.retrieve(evidence_terms(text), language)
    weighted = index.weighted(query_weights(text, terms), language)
    preserved = list(dict.fromkeys(exact[:4] + weighted + exact))[:8]
    return {"exact_tokens": exact, "sale_field_weights": weighted, "first_four_preserved": preserved}


def compare_stress(config, index, terms, evidence_terms):
    counts = defaultdict(Counter)
    examples = []
    groups = set()
    for record in normalized_rows(config["stress"]):
        expected = record["expected"]
        if not expected:
            continue
        groups.add(record["group"])
        menus = {name: menu_views(index, article, terms, evidence_terms)["first_four_preserved"]
                 for name, article in record["views"].items() if article}
        prior = expected in menus.get("original", ())
        challenger = expected in menus.get("prioritized", ())
        for label in ("all", record["stress_mode"], record["format"]):
            counts[label].update({"eligible": 1, "base_offered": prior, "prioritized_offered": challenger,
                                  "newly_offered": challenger and not prior, "lost_offer": prior and not challenger})
        if prior != challenger and len(examples) < 20:
            examples.append({"id": record["id"], "format": record["format"], "mode": record["stress_mode"],
                             "expected": expected, "base_offered": prior, "prioritized_offered": challenger})
    return {"unique_families": len(groups), "top_eight": counts, "examples": examples}


def native_rows(config, catalog):
    from runtime.supplier_input import iter_file_products

    sys.path.append(str(SOURCE_TASK / "tools"))
    from native_review import cached_source, read_native_review, read_review_manifest

    current = read_json(PROGRESS)
    blocked_families = set()
    for checkpoint in config["trained_checkpoints"]:
        events = read_json(verify_checkpoint(checkpoint) / "training.json")["events"]
        blocked_families.update(row["group"] for row in events)
    excluded = Counter()
    origins = []
    selected = {}
    conflicts = set()
    seen_identities = {}
    verified_sources = set()
    format_mapping = {
        "xlsx": "supplier-xlsx", "TSV": "supplier-tsv", "ZIP-supplier-TSV": "supplier-zip-tsv",
        "WebshopXML": "webshop-xml", "legacy-WebShopXML": "legacy-xml", "ZIP-WebshopXML": "webshop-zip-xml",
    }
    catalog_sha = digest(CATALOG)
    descriptors = {ref["file"]: (ref, "registered local supplier review") for ref in
                   config.get("annotation_manifests", [])}
    for path in config["annotation_configs"]:
        for panel in read_json(ROOT / path)["panels"].values():
            reference = panel["native_review"]
            descriptors[reference["file"]] = (reference, path)
    for descriptor, origin in descriptors.values():
        metadata = read_review_manifest(SOURCE_TASK, descriptor)
        source = metadata["source_name"]
        census = current["source_profile"][source]
        if metadata["catalog_sha256"] != catalog_sha or census["sha256"] != metadata["source_sha256"]:
            raise ValueError("Prior evaluation catalog or supplier reference changed")
        if source not in verified_sources:
            if digest(INPUT / source) != census["sha256"]:
                raise ValueError("The provided supplier input and independent annotation snapshot differ")
            verified_sources.add(source)
        if metadata.get("snapshot"):
            products = cached_source(metadata, metadata["snapshot"])
            reviewed = metadata
        else:
            reviewed, products, _ = read_native_review(SOURCE_TASK, descriptor, catalog, catalog_sha, iter_file_products)
        origins.append({"source": source, "input_sha256": census["sha256"], "annotation": descriptor,
                        "config": origin, "rows": len(reviewed["records"])})
        for locator, label in reviewed["records"].items():
            status = label["validation_status"]
            expected = label["expected"]
            if status not in {"provisional_exact", "insufficient"}:
                excluded["unresolved_label"] += 1
                continue
            if expected and (expected.count("/") != 3 or expected not in catalog.nodes):
                raise ValueError("A checked reference falls outside the official level-four catalog")
            if expected and expected.rsplit("/", 1)[0] in blocked_families:
                excluded["adapter_exposed_catalog_family"] += 1
                continue
            product = products[locator]
            group = label.get("evaluation_group", label["group_sha256"])
            identity = sha256(f"{source}|{locator}".encode()).hexdigest()
            if group in conflicts:
                excluded["group_labels_disagree"] += 1
                continue
            if identity in seen_identities:
                former_group, former_label = seen_identities[identity]
                excluded["duplicate_supplier_location"] += 1
                if expected != former_label:
                    excluded["location_labels_disagree"] += 1
                    selected.pop(former_group, None)
                    selected.pop(group, None)
                    conflicts.update((group, former_group))
                continue
            seen_identities[identity] = (group, expected)
            if group in selected:
                excluded["duplicate_supplier_group"] += 1
                if selected[group]["expected"] != expected:
                    excluded["group_labels_disagree"] += 1
                    del selected[group]
                    conflicts.add(group)
                continue
            selected[group] = {
                "id": f"native-{identity[:20]}", "source": source, "group": group, "expected": expected,
                "language": product.language, "fixture_language": product.language,
                "format": format_mapping[census["format"]], "kind": status, "evidence": product.evidence,
                "possible_leaves": [], "source_location": locator, "evidence_sha256": label["evidence_sha256"],
            }
    return list(selected.values()), {"origins": origins, "excluded": dict(excluded),
                                     "adapter_families_excluded": len(blocked_families)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    published = {}
    index = WeightedIndex(catalog, terms)
    if "golden" in config:
        published["golden"] = (list(normalized_rows(config["golden"])), {"panel": config["golden"],
                                "provenance": "frozen_catalog_anchored_source_shaped_confirmation"})
    if config.get("annotation_configs") or config.get("annotation_manifests"):
        update_current(phase="Verifying fingerprint-matched provisional Teacher references across the supplier sources")
        published["native"] = native_rows(config, catalog)
    summaries = {}
    for scope, (cases, provenance) in published.items():
        if not cases:
            raise ValueError(f"The selected {scope} panel is empty")
        base, weighted, preserved = Counter(), Counter(), Counter()

        def candidates():
            for record in cases:
                expected = record["expected"]
                rendered = menu_views(index, record, terms, evidence_terms)
                for counts, menu in zip((base, weighted, preserved), rendered.values()):
                    counts["cases"] += 1
                    counts["full_menus"] += len(menu) == 8
                    if expected:
                        counts["eligible"] += 1
                        counts["exact_at_1"] += bool(menu and menu[0] == expected)
                        counts["exact_at_8"] += expected in menu
                yield {**{field: record[field] for field in ("id", "expected", "group", "format")}, "menus": rendered}

        name = config["id"] + f"-{scope}"
        frozen = config.get("golden") if scope == "golden" else persist(FOLDER / f"{name}-evidence.jsonl.gz", cases)
        menus = persist(FOLDER / f"{name}-menus.jsonl.gz", candidates())
        summaries[scope] = {"evidence": frozen, "menus": menus, "provenance": provenance,
                            "records": len(cases), "groups": len({row["group"] for row in cases}),
                            "sources": dict(Counter(row.get("source", row["format"]) for row in cases)),
                            "menus_stats": {"exact_tokens": dict(base), "sale_field_weights": dict(weighted),
                                            "first_four_preserved": dict(preserved)}}
        update_current(phase=f"Froze {len(cases):,} independently scoped {scope} records with candidate menus",
                       breadth_profile={f"{key} scoped records": panel["records"] for key, panel in summaries.items()})
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"panels": summaries, "seconds": monotonic() - entry, "stress_retrieval": None})
    stress = compare_stress(config, index, terms, evidence_terms) if config.get("stress") else {}
    write_json(output, {"panels": summaries, "seconds": monotonic() - entry, "stress_retrieval": stress})
    update_current(phase="Saved independent evaluation panels and full-menu availability",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   hill_metrics={f"stress · {label}": value for label, value in stress.get("top_eight", {}).get("all", {}).items()},
                   device="cpu")


if __name__ == "__main__":
    main()
