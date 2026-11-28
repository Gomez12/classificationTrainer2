"""Find archived labeled score rows that reproduce the local CLI recipe."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
from time import monotonic

from baseline import LETTERS, PROMPT, summarize
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs, conversation
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def reference_key(revision, adapter_files, messages, menu, policy):
    body = {"revision": revision, "checkpoint": adapter_files, "messages": messages,
            "menu": menu, "policy": policy}
    return sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def replay(config, source, archive, catalog, retrieve, locale, product_type, model):
    ratings, cases, accepted = Counter(), [], []
    scores = {row["id"]: row for row in source_rows(archive)}
    for row in normalized_rows(source):
        score = scores.pop(row["id"])
        if any(row[key] != score[key] for key in ("group", "expected", "language", "format")):
            raise ValueError("The archived decision belongs to different ground truth or source metadata")
        if row["expected"] and row["expected"] not in catalog.leaves:
            raise ValueError("The archived target is no longer in the current catalog")
        menu = retrieve(row)
        cases.append({**row, "menu": menu})
        ratings["records"] += 1
        if menu != score["menu"]:
            ratings["changed CLI menu"] += 1
            continue
        if not menu:
            ratings["no CLI menu"] += 1
            continue
        language = locale(row)
        messages = conversation({**row, "language": language}, menu, PROMPT.read_text(), product_type, catalog,
                                unknown_choice_locales=config["aliases"])
        key = reference_key(model["revision"], config["adapter"]["files"], messages, menu, config["rank_margins"])
        active = LETTERS[:len(menu)] + "X"
        if key != score.get("reference_key"):
            ratings["unverified prompt or model fingerprint"] += 1
        elif (not all(letter in score["scores"] and isfinite(score["scores"][letter]) for letter in active)
              or max(active, key=score["scores"].get) != score["answer"]
              or choose(score, config["rank_margins"])["prediction"] != score["prediction"]):
            ratings["unverified score replay"] += 1
        else:
            ratings["fully reusable"] += 1
            accepted.append({**score, "scores": {letter: score["scores"][letter] for letter in active}})
    if scores:
        raise ValueError("The archived score set has extra cases")
    return ratings, cases, accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.ingest import Product
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_locale import CatalogChoiceLocale

    catalog = Catalog(ROOT / config["current_catalog"])
    model = read_json(PROGRESS)["model"]
    matcher = CatalogChoiceLocale(catalog)
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def locale(row):
        current = row["language"]
        if current == "und" and matcher.match(row["evidence"]) == config["typed_choice_locale"]:
            return config["typed_choice_locale"]
        return current

    def retrieve(row):
        if not terms(row["evidence"]):
            return []
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, roles,
                               product_fields)["fused_eight"]

    result = {}
    for name, entry in config["cohorts"].items():
        counts, rows, cached = replay(config, entry["panel"], entry["trace"], catalog, retrieve, locale, Product, model)
        result[name] = {
            "kind": entry["kind"], "counts": counts, "decision_metrics": summarize(cached),
            "panel": persist(FOLDER / f"{config['id']}-{name}-panel.jsonl.gz", rows),
            "accepted": persist(FOLDER / f"{config['id']}-{name}-verified-scores.jsonl.gz", cached),
        }
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": result, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Verified archived model scores against the real CLI retrieval and prompts",
                   hill_metrics={scope: value["counts"]["fully reusable"] for scope, value in result.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
