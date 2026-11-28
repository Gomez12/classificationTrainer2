"""Freeze matched real ifm articles with independent labels and local-language options."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current


def prepare(config, options):
    reference = list(normalized_rows(config["reviewed_panel"]))
    identities = {row["product_id"]: row for row in normalized_rows(config["translation_groups"])}
    original, additional, missing = [], [], []
    for row in reference:
        identity = identities[row["product_id"]]
        locales = identity["locales"]
        dutch = locales["nl"]
        if dutch["evidence"] != row["evidence"] or dutch["location"] != row["alternative_location"]:
            raise ValueError("The retained Dutch text is different from the independently reviewed input")
        if set(locales) != {"de", "en", "nl"}:
            missing.append(row["product_id"])
            continue
        original.append({**row, "translation_group_sha256": identity["source_group_sha256"], "locale_view": "nl"})
        for locale in ("de", "en"):
            article = locales[locale]
            evidence = article["evidence"]
            derived = {**row, "id": f"{row['id']}-{locale}", "parent_case_id": row["id"], "language": locale,
                       "fixture_language": locale, "locale_view": locale, "source": article["source"],
                       "format": "Native BMEcat 2005 manufacturer locale", "source_location": article["location"],
                       "translation_group_sha256": identity["source_group_sha256"],
                       "evidence": evidence, "challenger_evidence": evidence}
            derived.pop("alternative_location")
            menu = options(derived)
            additional.append({**derived, "menu": menu, "candidate_menu": menu})
    return original, additional, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")

    def options(row):
        views = menu_views(index, row, terms, evidence_terms)
        return candidate_menus(row, views, lexical, role, product_fields)["fused_eight"]

    original, new, missing = prepare(config, options)
    if len(new) != len(original) * 2 or len({row["group"] for row in original}) != len(original):
        raise ValueError("A complete translation pair or independent product family is missing")
    verify_panel_exposure({row["id"]: row for row in [*original, *new]}, verify_checkpoint(config["adapter"]))
    path = FOLDER / f"{config['id']}.json"
    reference_panel = persist(FOLDER / f"{config['id']}-nl.jsonl.gz", original)
    new_panel = persist(FOLDER / f"{config['id']}-de-en.jsonl.gz", new)
    offers = Counter(row["locale_view"] for row in [*original, *new] if row["expected"] and row["expected"] in row["menu"])
    write_json(path, {"catalog": catalog.version, "reference_panel": reference_panel, "new_panel": new_panel,
                      "groups": len(original), "kinds": Counter(row["kind"] for row in original),
                      "exact_options_offered": offers, "only_dutch_within_verified_sample": missing,
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Verified matched German, English and Dutch evidence for {len(original)} independently graded products",
                   hill_metrics=dict(offers), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
