"""Freeze candidate menus for multiple evidence fields on the same source articles."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def sample_articles(source, config):
    title_field = config["evidence_fields"][0]
    mandatory = set(config["include_product_ids"])
    buckets = defaultdict(list)
    selected = {}
    for row in source:
        identity = row["product_id"]
        words = re.findall(r"[^\W\d_]{3,}", row[title_field].casefold(), re.UNICODE)
        signature = tuple(words[1:4])
        priority = sha256(f"{config['seed']}|{identity}".encode()).digest()
        if identity in mandatory:
            selected[identity] = row, signature
        else:
            buckets[signature].append((priority, row))
    if set(selected) != mandatory:
        raise ValueError("An explicitly selected source article is missing")
    for signature, items in sorted(buckets.items(), key=lambda item: min(priority for priority, _ in item[1])):
        if len(selected) >= config["max_articles"]:
            break
        _, article = min(items, key=lambda item: item[0])
        selected[article["product_id"]] = article, signature
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    valid = set(catalog.leaves)
    selected = sample_articles(normalized_rows(config["source"]), config)
    status = Counter()
    baseline_field = config["evidence_fields"][0]

    def produce():
        for article, signature in selected:
            if monotonic() >= stop:
                raise TimeoutError("The matched source evidence comparison did not finish")
            options = {}
            for field in config["evidence_fields"]:
                row = {"evidence": article[field], "language": config["language"]}
                cache_key = row["evidence"]
                existing = next((options[key] for key in options if article[key] == cache_key), None)
                if existing is None:
                    existing = candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role,
                                               product_fields)["fused_eight"]
                if len(existing) != len(set(existing)) or set(existing) - valid:
                    raise ValueError("An option is repeated or missing from the current catalog")
                options[field] = existing
                status[f"{field} offered choices"] += bool(existing)
                status[f"{field} changed menu"] += existing != options[baseline_field]
            identity = sha256(f"{config['source']['sha256']}|{article['product_id']}".encode()).hexdigest()
            yield {**article, "id": f"supplier-options-{identity[:20]}", "source_group_sha256": identity,
                   "language": config["language"], "name_signature": signature, "menus": options}

    archive = persist(FOLDER / f"{config['id']}-ungraded-matched-menus.jsonl.gz", produce())
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "source": config["source"], "panel": archive,
                      "input_fields": config["evidence_fields"], "counts": status,
                      "distinct_name_signatures": len({signature for _, signature in selected}),
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Compared source-specific menus for {archive['records']:,} supplier product groups",
                   hill_metrics=dict(status), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
