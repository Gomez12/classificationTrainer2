"""Measure semantic leaf choices on matched supplier and protected synthetic products."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, load_components
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from hill_semantic_family_index import representations
from hill_semantic_family_recall import normalize, product_text
from hill_semantic_leaf_index import planned_leaves
from teacher import FOLDER, PROGRESS, RELEASE, update_current


class LeafVectors:
    def __init__(self, receipts, catalog, catalog_sha):
        self.setup = None
        blocks = defaultdict(list)
        labels = []
        locales = []
        registered = set()
        by_catalog = planned_leaves(catalog)
        for receipt in receipts:
            reference = read_json(ROOT / receipt)
            spec = {key: reference[key] for key in ("adapter", "model_revision", "middle_layer", "max_tokens", "dimensions")}
            if reference["catalog_sha256"] != catalog_sha or self.setup not in (None, spec):
                raise ValueError("Catalog leaf vector slices are not compatible")
            self.setup = spec
            artifact = ROOT / reference["vectors"]["path"]
            if digest(artifact) != reference["vectors"]["sha256"]:
                raise ValueError("Catalog leaf vector artifact changed")
            with np.load(artifact, allow_pickle=False) as data:
                leaves = data["paths"].tolist()
                interval = by_catalog[reference["start"]:reference["next_offset"]]
                if interval != leaves or len(leaves) != reference["records"]:
                    raise ValueError("Leaf vectors did not preserve the declared label-independent slice")
                for name in ("middle", "final"):
                    block = np.asarray(data[name], dtype=np.float32)
                    if block.shape != (len(leaves), spec["dimensions"]):
                        raise ValueError("Catalog vectors have an unexpected feature shape")
                    blocks[name].append(block)
            locale = reference["locale"].split("-", 1)[0]
            keys = {(leaf, locale) for leaf in leaves}
            if registered & keys:
                raise ValueError("Leaf slices repeat a path and locale")
            registered.update(keys)
            labels.extend(leaves)
            locales.extend([locale] * len(leaves))
        self.labels = np.array(labels)
        self.locales = np.array(locales)
        self.indexed = set(labels)
        self.centers, self.matrices = {}, {}
        for name, parts in blocks.items():
            matrix = np.concatenate(parts)
            self.centers[name] = matrix.mean(axis=0)
            self.matrices[name] = normalize(matrix - self.centers[name])

    def ranked(self, name, queries, languages, limit=96):
        query = normalize(queries - self.centers[name])
        values = query @ self.matrices[name].T
        for scores, language in zip(values, languages, strict=True):
            scores += 0.02 * (self.locales == language.split("-", 1)[0])
            ranked = np.argsort(-scores, kind="stable")
            result = {}
            for i in ranked:
                result.setdefault(str(self.labels[i]), float(scores[i]))
                if len(result) >= limit:
                    break
            yield result


def options(row, base, rankings, lexical, fields):
    title, details, traits = fields(row["evidence"])
    full = [leaf for leaf, _ in lexical.retrieve(row["evidence"], 96, row["language"])]
    focused = [leaf for leaf, _ in lexical.retrieve(". ".join(p for p in (title, traits, details[:180]) if p),
                                                   96, row["language"])]
    lexical_pool = ranked_union(((1, full), (1.25, focused)))
    semantic = ranked_union(((1, rankings["final"]), (0.82, rankings["middle"])))
    combined = ranked_union(((1, lexical_pool), (1, rankings["final"]), (0.62, rankings["middle"])))
    outside = set(base)
    semantic_new = [leaf for leaf in semantic if leaf not in outside]
    lexical_set = set(lexical_pool)
    semantic_set = set(semantic)
    agreed = [leaf for leaf in combined if leaf in lexical_set and leaf in semantic_set and leaf not in outside]
    lexical_only = [leaf for leaf in lexical_pool if leaf not in outside]
    return {"incumbent": base,
            "lexical_append": merge_menu(base, lexical_only[:2], width=10),
            "semantic_append": merge_menu(base, semantic_new[:2], width=10),
            "agreement_append": merge_menu(base, agreed[:2], width=10),
            "semantic_reserve": merge_menu(base[:7], semantic_new[:1], base),
            "agreement_reserve": merge_menu(base[:7], agreed[:1], base)}, lexical_pool, semantic, agreed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import product_fields

    current = ROOT / config["current_catalog"]
    catalog = Catalog(current)
    index = LeafVectors(config["slices"], catalog, digest(current))
    valid = set(catalog.leaves)
    if index.setup["model_revision"] != progress["model"]["revision"]:
        raise ValueError("Leaf query model differs from the indexed model")
    adapter = index.setup["adapter"]
    folder = verify_checkpoint(adapter) if adapter else None
    _, _, model = load_components(progress, folder.as_posix() if folder else None)
    lexical = ProductSearch(catalog)
    cohorts = {}
    total = 0
    last_report = started
    for name, descriptor in config["cohorts"].items():
        rows = list(normalized_rows(descriptor["panel"]))
        if folder:
            verify_panel_exposure({row["id"]: row for row in rows}, folder)
        source = list(normalized_rows(descriptor["menus"])) if "menus" in descriptor else rows
        lookup = {row["id"]: row["menus"][descriptor["menu_key"]] for row in source}
        if len(rows) != len(lookup) or {row["id"] for row in rows} != set(lookup):
            raise ValueError("The benchmark does not have one frozen menu per product")
        metrics = defaultdict(lambda: defaultdict(Counter))
        examples, hits = defaultdict(list), defaultdict(set)
        diagnostic = Counter()

        def outcomes():
            nonlocal total, last_report
            width = config["batch_width"]
            for start in range(0, len(rows), width):
                if monotonic() >= stop:
                    raise TimeoutError("The matched semantic leaf comparison did not finish")
                batch = rows[start:start + width]
                texts = [product_text(row, product_fields) for row in batch]
                middle, final = representations(model, texts, middle_layer=index.setup["middle_layer"],
                                                max_tokens=index.setup["max_tokens"])
                languages = [row["language"] for row in batch]
                ranks = {"middle": list(index.ranked("middle", middle, languages)),
                         "final": list(index.ranked("final", final, languages))}
                for i, row in enumerate(batch):
                    identity, expected = row["id"], row["expected"]
                    original = [leaf for leaf in lookup[identity] if leaf in valid]
                    if expected and expected not in valid:
                        raise ValueError("A matched candidate reference is outside the current snapshot")
                    arms, pool, semantic, agreement = options(row, original, {key: view[i] for key, view in ranks.items()},
                                                              lexical, product_fields)
                    status = "target indexed" if expected in index.indexed else "target outside index" if expected else "review"
                    for policy, candidates in arms.items():
                        if set(candidates) - valid or len(set(candidates)) != len(candidates):
                            raise ValueError("Invalid candidate in semantic result")
                        for group in ("all", status, f"language::{row['language']}"):
                            record_measure(metrics[group][policy], candidates, original, expected)
                        if expected in candidates:
                            hits[policy].add(expected)
                    if expected and expected not in original:
                        diagnostic.update({"missing": 1, "missing target indexed": expected in index.indexed,
                                           "in deep lexical": expected in pool, "in semantic": expected in semantic,
                                           "in agreement": expected in agreement})
                        if expected in index.indexed:
                            improved = any(expected in choices for choices in arms.values())
                            bucket = "rescued" if improved else "missing inside index"
                            if len(examples[bucket]) < 18:
                                examples[bucket].append({"id": identity, "expected": expected,
                                                         "caption": catalog.nodes[expected]["nl-NL"],
                                                         "evidence": row["evidence"][:460],
                                                         "semantic_rank": semantic.index(expected) + 1 if expected in semantic else None,
                                                         "lexical_rank": pool.index(expected) + 1 if expected in pool else None,
                                                         "arms": {key: expected in value for key, value in arms.items()}})
                    total += 1
                    if monotonic() - last_report >= 30:
                        last_report = monotonic()
                        update_current(phase=f"Compared semantic leaf menus for {total:,} matched articles",
                                       hill_metrics={"paired products": total, "indexed leaves": len(index.indexed)},
                                       device=model.device)
                    yield {"id": identity, "expected": expected, "menus": arms, "target_indexed": expected in index.indexed}

        trace = persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", outcomes())
        cohorts[name] = {"metrics": metrics, "trace": trace, "examples": examples, "diagnostics": diagnostic,
                         "distinct_reached": {key: len(items) for key, items in hits.items()}}
    receipt = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "paired": total, "index_leaves": len(index.indexed), "slices": config["slices"],
              "panels": cohorts, "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase=f"Measured semantic retrieval against {total:,} matched cases",
                   hill_metrics={name: outcome["distinct_reached"] for name, outcome in cohorts.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device=model.device)


if __name__ == "__main__":
    main()
