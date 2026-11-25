"""Compare hidden-state family retrieval with a frozen lexical shortlist."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np

from breadth_retrieval import normalized_rows, query_weights
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_family_menus import FamilyOptions
from hill_model import assert_inputs, bounded_stop, load_components
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from hill_semantic_family_index import representations
from teacher import CATALOG, FOLDER, PROGRESS, update_current


def normalize(matrix):
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm <= 1e-8):
        raise ValueError("A semantic representation must be finite and nonzero")
    return matrix / norm


class FamilyVectors:
    def __init__(self, descriptor, catalog, model_revision):
        artifact = descriptor["vectors"]
        path = (ROOT / artifact["path"]).resolve()
        if (not path.is_relative_to(ROOT / ".artifacts/ezbaseclassification") or digest(path) != artifact["sha256"]
                or descriptor["model_revision"] != model_revision or descriptor["catalog_sha256"] != digest(CATALOG)):
            raise ValueError("The frozen family index does not match the catalog and model")
        with np.load(path, allow_pickle=False) as data:
            self.documents = len(data["paths"])
            self.families, self.positions = np.unique(data["paths"], return_inverse=True)
            self.locales = np.asarray([tag.split("-")[0] for tag in data["locales"]])
            arrays = {name: np.asarray(data[name], dtype=np.float32) for name in ("middle", "final")}
        if (self.documents != descriptor["records"] or self.documents != len(self.locales)
                or len(self.families) != descriptor["distinct_families"]
                or any(family not in catalog.nodes or family.count("/") != 2 for family in self.families)
                or any(array.shape != (self.documents, descriptor["feature_size"]) for array in arrays.values())):
            raise ValueError("The catalog index has inconsistent family identities or shapes")
        self.centers = {name: matrix.mean(axis=0) for name, matrix in arrays.items()}
        self.centers.update({f"{name}_raw": np.zeros_like(center) for name, center in list(self.centers.items())})
        self.units = {name: normalize(arrays[name.split("_")[0]] - center)
                      for name, center in self.centers.items()}

    def ranked(self, name, queries, languages, limit):
        query = normalize(queries - self.centers[name])
        scores = query @ self.units[name].T
        for query_scores, language in zip(scores, languages, strict=True):
            tag = language.split("-")[0]
            query_scores += 0.025 * (self.locales == tag)
            family_scores = np.full(len(self.families), -np.inf, dtype=np.float32)
            np.maximum.at(family_scores, self.positions, query_scores)
            order = np.argsort(-family_scores, kind="stable")[:limit]
            yield [(str(self.families[idx]), float(family_scores[idx])) for idx in order]


def product_text(row, product_fields):
    title, description, traits = product_fields(row["evidence"])
    if title:
        return ". ".join(piece for piece in (title[:180], description[:140], traits[:90]) if piece)
    return description[:250] or row["evidence"][:250]


def semantic_leaf(ranking, row, menu, family_search, tokenize):
    known = {leaf.rpartition("/")[0] for leaf in menu}
    weights = query_weights(row["evidence"], tokenize)
    for family, _ in ranking[:4]:
        if family in known:
            continue
        candidates = family_search.children_for(family, weights, row["language"])
        if candidates:
            return candidates[0][1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    descriptor = read_json(ROOT / config["index_descriptor"])
    adapter = config.get("adapter")
    if descriptor.get("adapter") != adapter:
        raise ValueError("The query model and family index must use the same adapter")
    checkpoint = verify_checkpoint(adapter) if adapter else None
    catalog, _, model = load_components(progress, checkpoint.as_posix() if checkpoint else None)
    from runtime.catalog import terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import product_fields

    index = FamilyVectors(descriptor, catalog, progress["model"]["revision"])
    search = FamilyOptions(catalog, terms, evidence_terms, ProductSearch)
    result = {}
    count = 0
    last_report = started
    for label, cohort in config["cohorts"].items():
        panel = list(normalized_rows(cohort["panel"]))
        if checkpoint:
            verify_panel_exposure({row["id"]: row for row in panel}, checkpoint)
        menus = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])}
        if len(panel) != len(menus) or {row["id"] for row in panel} != menus.keys():
            raise ValueError("The semantic scorer needs matched and unique input and menu inventories")
        metrics = defaultdict(lambda: defaultdict(Counter))
        examples, archive = [], []
        width = config["batch_width"]
        for offset in range(0, len(panel), width):
            if monotonic() >= stop:
                break
            batch = panel[offset:offset + width]
            texts = [product_text(row, product_fields) for row in batch]
            mid, final = representations(model, texts, middle_layer=descriptor["middle_layer"],
                                         max_tokens=descriptor["max_tokens"])
            languages = [row["language"] for row in batch]
            views = {name: list(index.ranked(name, mid if name.startswith("middle") else final, languages, 20))
                     for name in config["vector_views"]}
            for position, row in enumerate(batch):
                identity, expected = row["id"], row["expected"]
                original = menus[identity]
                family = expected.rpartition("/")[0] if expected else None
                known_families = {leaf.rpartition("/")[0] for leaf in original}
                candidates = {"fused_eight": original}
                rankings = {name: hits[position] for name, hits in views.items()}
                properties = ("all", f"source::{row['source']}", f"language::{row['language']}")
                for name, ranking in rankings.items():
                    extra = semantic_leaf(ranking, row, original, search, terms)
                    appendix = [] if extra is None else [extra]
                    candidates[f"{name}_reserve"] = merge_menu(original[:7], appendix, original)
                    candidates[f"{name}_append"] = merge_menu(original, appendix, width=9)
                    parents = [path for path, _ in ranking]
                    for field in properties:
                        m = metrics[field][f"families_{name}"]
                        m["records"] += 1
                        if family:
                            m["eligible"] += 1
                            for size in (1, 3, 8, 20):
                                found = family in parents[:size]
                                m[f"at_{size}"] += found
                                m[f"new_at_{size}"] += found and family not in known_families
                for name, menu in candidates.items():
                    for field in properties:
                        record_measure(metrics[field][name], menu, original, expected)
                if family and family not in known_families and len(examples) < 24:
                    recovered = [name for name, ranking in rankings.items() if family in [p for p, _ in ranking[:8]]]
                    if recovered:
                        examples.append({"id": identity, "expected": expected, "source": row["source"],
                                         "text": texts[position], "ranked_families": {n: rankings[n][:8] for n in recovered}})
                archive.append({"id": identity, "menus": candidates, "rankings": rankings})
            count += len(batch)
            if monotonic() - last_report > 25:
                last_report = monotonic()
                update_current(phase=f"Measured semantic family recall on {count:,} items",
                               hill_metrics={"catalog families compared": len(index.families), "items compared": count},
                               device=model.device)
        output_rows = persist(FOLDER / f"{config['id']}-{label}-menus.jsonl.gz", archive)
        result[label] = {"records": len(archive), "target_records": len(panel), "complete": len(archive) == len(panel),
                         "metrics": metrics, "examples": examples, "menus": output_rows}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"cohorts": result, "index_families": len(index.families), "index_entries": index.documents,
                        "records": count, "seconds": monotonic() - started})
    update_current(phase=f"Completed paired candidate measurements for {count:,} cases",
                   hill_metrics={"matched inputs": count, "catalog families indexed": len(index.families)},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device=model.device)


if __name__ == "__main__":
    main()
