"""Freeze new broad confirmation families with rich supplier-style evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import LOCALES, make_exact, make_review, order
from breadth_retrieval import WeightedIndex
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, SOURCE_TASK, update_current


def drafts(catalog, available, config):
    forms = ("supplier-tsv", "webshop-xml", "supplier-xlsx", "webshop-zip-xml")
    paths = CatalogPaths(catalog)
    groups = defaultdict(list)
    for leaf in catalog.leaves:
        prefix = leaf.rpartition("/")[0]
        if prefix not in available or not all(all(catalog.labels(leaf, tag)) for tag in LOCALES):
            continue
        if all(paths.candidates({tag: paths.paths[leaf][tag]}) == {leaf} for tag in LOCALES):
            groups[prefix].append(leaf)
    seed = config["seed"]
    prefix = config.get("case_id_prefix", "confidence-broad-confirm")
    branches = Counter()
    for position in range(config["records"]):
        locale = LOCALES[position % len(LOCALES)]
        group_offset = position // len(LOCALES)
        control = group_offset % 4 == 0
        mode = (0, 4, 5, 8)[group_offset % 4]
        eligible = [family for family, leaves in groups.items() if not control or
                    len({catalog.nodes[leaf][locale] for leaf in leaves}) >= 2]
        family = min(eligible, key=lambda key: (branches[key.split("/")[0]], order(seed, f"{position}|{key}")))
        leaves = sorted(groups.pop(family), key=lambda leaf: order(seed, f"{position}|{leaf}"))
        leaf = leaves[0]
        peer = next((value for value in leaves[1:] if catalog.nodes[value][locale] != catalog.nodes[leaf][locale]), None)
        branches[family.split("/")[0]] += 1
        factory = (make_review(catalog, family, (leaf, peer), locale, mode, position) if control else
                   make_exact(catalog, leaf, locale, mode, position, peer))
        raw = factory["input"]
        raw["attributes"][LOCALIZED[locale][1]] = " / ".join(paths.paths[leaf][locale][:-1])
        yield {
            **factory, "id": f"{prefix}-{position + 1:04d}",
            "format": forms[(group_offset // len(forms)) % len(forms)],
            "source": "independent protected synthetic supplier layout",
            "scope_evidence": "full catalog path and order evidence" if not control else "unselected catalogue variant",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path[:0] = [str(RELEASE), str(SOURCE_TASK / "tools")]
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    occupied = {event["group"] for event in read_json(checkpoint / "training.json")["events"]}
    for descriptor in config["excluded_panels"]:
        for row in rows(descriptor):
            occupied.add(row["group"])
            if row["expected"]:
                occupied.add(row["expected"].rpartition("/")[0])
    protected = set(read_json(ROOT / config["protection_registry"])["family_ids"]) - occupied
    authored = list(drafts(catalog, protected, config))
    rejected = Counter()
    with TemporaryDirectory(dir=FOLDER, prefix="confidence-broad-") as temporary:
        cases = [row for _, row in parse_batch(authored, catalog, iter_file_products, Path(temporary), rejected)]
    if len(cases) != len(authored) or rejected:
        raise ValueError(f"At least one independent confirmation source lost its labels: {dict(rejected)}")
    verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    for row in cases:
        views = menu_views(index, row, terms, evidence_terms)
        row["menu"] = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
    output = FOLDER / f"{config['id']}.json"
    result = {
        "catalog": catalog.version, "purpose": "protected broad confidence confirmation",
        "training_eligible": False, "groups": len({row["group"] for row in cases}),
        "panel": persist(output.with_suffix(".jsonl.gz"), cases),
        "fixtures": persist(output.with_name(output.stem + "-fixtures.jsonl.gz"), authored),
        "formats": Counter(row["format"] for row in cases),
        "languages": Counter(row["fixture_language"] for row in cases),
        "departments": Counter(row["group"].split("/", 1)[0] for row in cases),
        "exact": sum(bool(row["expected"]) for row in cases),
        "exact_offered": sum(row["expected"] in row["menu"] for row in cases),
        "seconds": monotonic() - started,
    }
    write_json(output, result)
    update_current(phase="Froze new protected broad case groups before contextual confidence selection",
                   hill_metrics={"new independent groups": result["groups"], "exact offered": result["exact_offered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
