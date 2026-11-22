"""Measure exact-search discovery across the entire catalog family inventory."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from safetensors.torch import load_file, save_file

from adapter_trials import load_adapter
from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from role_retrieval import product_fields
from train_retrieval_adapter import (article_text as contrast_query, embeddings as contrast_vectors,
                                    family_text as contrast_family)
from xml_context_search import XMLContextSearch, article_query


LAYERS = ("middle", "final")
DEPTHS = (1, 4, 8, 16, 48)


def family(path):
    return path.rsplit("/", 1)[0]


def family_text(catalog, path):
    labels = catalog.nodes[path]
    return " | ".join(dict.fromkeys(labels[tag] for tag in ("nl-NL", "en", "fr", "de") if tag in labels))


def embed(model, texts, maximum_tokens, middle_layer):
    torch = model.torch
    batch = model.tokenizer(texts, padding=True, truncation=True, max_length=maximum_tokens,
                            add_special_tokens=True, return_tensors="pt").to(model.device)
    mask = batch["attention_mask"].unsqueeze(-1)
    captured = {}

    def capture(_module, _inputs, output):
        captured["middle"] = pool(output, mask)

    core = model.model.model
    hook = core.layers[middle_layer].register_forward_hook(capture)
    try:
        with torch.inference_mode():
            output = core(**batch, use_cache=False).last_hidden_state
            captured["final"] = pool(output, mask)
    finally:
        hook.remove()
    return captured


def pool(hidden, mask):
    return ((hidden.float() * mask).sum(1) / mask.sum(1)).cpu().contiguous()


def article_text(product):
    title, description, properties = product_fields(product.evidence)
    return " | ".join(dict.fromkeys(part for part in (description, title, properties) if part)) or product.evidence


def matched_family_vectors(model, texts, maximum_tokens):
    with model.torch.inference_mode():
        with model.model.disable_adapter():
            base = contrast_vectors(model, texts, maximum_tokens, model.model).cpu()
        adapted = contrast_vectors(model, texts, maximum_tokens, model.model).cpu()
    return {"base_family": base, "learned_family": adapted}


def match_positions(ranking, expected):
    return ranking.index(expected) + 1 if expected in ranking else None


def reserve(original, candidates, alternative):
    original_families = {family(path) for path in original[:8]}
    return next((candidates[path] for path in alternative[:8]
                 if path not in original_families and path in candidates), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "retrieval_panels": {}, "retrieval_metrics": {}}
    last_update = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        scale = 1 if sys.platform == "darwin" else 1024
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * scale)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Loading the sealed model and catalog family inventory", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The registered reference package changed")
    package_name = "whole_catalog_family_runtime"
    parse = reader(bundle, package_name)
    engine = import_module(f"{package_name}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    torch = model.torch
    model.tokenizer.padding_side = "right"
    current.update(device=model.device, standalone_bundle={"release_id": manifest["release_id"],
                   "manifest_sha256": checksum, "path": bundle.relative_to(ROOT).as_posix()})
    controls = spec["family_embedding"]
    adapter = spec.get("learned_family_adapter")
    layers = LAYERS
    render_family = family_text
    render_query = article_text
    encode = lambda texts, tokens: embed(model, texts, tokens, controls["middle_layer"])
    if adapter:
        model.model = load_adapter(ROOT, model.model, adapter)
        layers = ("base_family", "learned_family")
        render_family = contrast_family
        render_query = lambda product: contrast_query(product.evidence)
        encode = lambda texts, tokens: matched_family_vectors(model, texts, tokens)
        current["learned_adapter"] = adapter
    indexed = {path: render_family(engine.catalog, path)
               for path in engine.catalog.nodes if path.count("/") == 2}
    if not indexed or not all(indexed.values()):
        raise ValueError("The catalog family inventory is incomplete")
    ordered = sorted(indexed, key=lambda path: (len(indexed[path]), path))
    batch_size = controls["catalog_batch"]
    shard_size = controls["shard_size"]
    profile = {
        "catalog": manifest["catalog"]["version"], "model": manifest["models"][0]["revision"],
        "implementation_sha256": digest(Path(__file__)), "profile": controls,
        "ordered_families_sha256": sha256(json.dumps(indexed, sort_keys=True).encode()).hexdigest(),
        "catalog_families": len(ordered), "device": model.device,
    }
    if adapter:
        profile["adapter_sha256"] = adapter["files"]["adapter_model.safetensors"]
        profile["contrast_source_sha256"] = digest(Path(__file__).with_name("train_retrieval_adapter.py"))
    cache_id = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    cache = ROOT / ".artifacts/catalog-family-index" / cache_id
    cache.mkdir(parents=True, exist_ok=True)
    receipt_path = cache / "manifest.json"
    artifact = read_json(receipt_path) if receipt_path.exists() else {**profile, "id": cache_id, "shards": {}}
    if any(artifact[key] != value for key, value in profile.items()):
        raise ValueError("Cached family index profile differs")
    index = {"target": len(ordered), "encoded": 0, "reused": 0, "fresh": 0,
             "manifest": str(receipt_path.relative_to(ROOT)), "id": cache_id}
    current["family_index"] = index
    accumulated = {layer: [] for layer in layers}
    for start in range(0, len(ordered), shard_size):
        paths = ordered[start:start + shard_size]
        name = f"families-{start:05}.safetensors"
        file = cache / name
        recorded = artifact["shards"].get(name)
        if recorded:
            if not file.is_file() or recorded != {"sha256": digest(file), "rows": len(paths), "start": start}:
                raise ValueError("Cached family vectors changed")
            values = load_file(file)
            if set(values) != set(layers) or any(tensor.shape[0] != len(paths) for tensor in values.values()):
                raise ValueError("Cached family vectors have an unexpected shape")
            index["reused"] += len(paths)
        else:
            chunks = {layer: [] for layer in layers}
            for offset in range(0, len(paths), batch_size):
                if not available():
                    current.update(status="partial", finished_at=now())
                    publish("Saved completed index shards for a later review", True)
                    return
                batch = paths[offset:offset + batch_size]
                encoded = encode([indexed[path] for path in batch], controls["catalog_tokens"])
                for layer in layers:
                    chunks[layer].append(encoded[layer].to(torch.float16))
                index["fresh"] += len(batch)
                publish(f"Encoding all catalog families · {index['fresh'] + index['reused']}/{len(ordered)}")
            values = {layer: torch.cat(parts) for layer, parts in chunks.items()}
            temporary = file.with_suffix(".tmp")
            save_file(values, temporary)
            temporary.replace(file)
            artifact["shards"][name] = {"rows": len(paths), "start": start, "sha256": digest(file)}
            write_json(receipt_path, artifact)
        for layer in layers:
            accumulated[layer].append(values[layer])
        index["encoded"] += len(paths)
    artifact["completed"] = True
    write_json(receipt_path, artifact)
    index["manifest_sha256"] = digest(receipt_path)
    matrices = {layer: torch.cat(shards).float() for layer, shards in accumulated.items()}
    centers = {layer: torch.zeros(matrix.shape[1]) if adapter else matrix.mean(0)
               for layer, matrix in matrices.items()}
    normalize = torch.nn.functional.normalize
    normalized = {layer: normalize(matrix - centers[layer], dim=1) for layer, matrix in matrices.items()}
    baseline = XMLContextSearch(engine.search, "xml_rank_article_fields")
    if adapter:
        deployed = import_module(f"{package_name}.machine_function_search").MachineFunctionSearch
        baseline = deployed(engine.catalog, engine.search)
    baseline_families = XMLContextSearch(engine.search, "xml_rank_description_primary")
    elapsed = []
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, descriptor in spec["panels"].items():
            if not available():
                break
            rows, products = load_panel(descriptor, spec["sample_seed"], parse, engine, manifest, folder)
            if len(rows) != descriptor["count"]:
                raise ValueError("The frozen panel count changed")
            eligible = [row for row in rows if row["expected"]]
            panel = {"target": len(eligible), "paired": 0, "groups": len({row["group"] for row in eligible}),
                     "families": len({family(row["expected"]) for row in eligible}),
                     "evidence_kind": "native provisional" if descriptor.get("native_review") else "synthetic development"}
            current["retrieval_panels"][name] = panel
            metrics = {mode: Counter() for mode in ("lexical", "description_lexical", *layers)}
            current["retrieval_metrics"][name] = metrics
            query_batch = controls["query_batch"]
            for start in range(0, len(eligible), query_batch):
                if not available():
                    break
                batch = eligible[start:start + query_batch]
                selected = [products[row["id"]] for row in batch]
                started = monotonic()
                queries = encode([render_query(product) for product in selected], controls["query_tokens"])
                elapsed.append(monotonic() - started)
                scores = {layer: normalize(queries[layer] - centers[layer], dim=1) @ normalized[layer].T
                          for layer in layers}
                for offset, (row, product) in enumerate(zip(batch, selected, strict=True)):
                    expected = row["expected"]
                    expected_family = family(expected)
                    original = [path for path, _ in baseline.retrieve_product(product, 48)]
                    description = [path for path, _ in baseline_families.retrieve_product(product, 48)]
                    rankings = {"lexical": list(dict.fromkeys(map(family, original))),
                                "description_lexical": list(dict.fromkeys(map(family, description)))}
                    choices = {}
                    full = engine.search.retrieve(article_query(product.evidence, False), len(engine.catalog.leaves),
                                                  product.language)
                    for leaf, _ in full:
                        choices.setdefault(family(leaf), leaf)
                    for layer in layers:
                        order = torch.argsort(scores[layer][offset], descending=True, stable=True)[:48].tolist()
                        rankings[layer] = [ordered[position] for position in order]
                    detail = {}
                    for mode, ranking in rankings.items():
                        observed = metrics[mode]
                        observed["eligible"] += 1
                        rank = match_positions(ranking, expected_family)
                        for cutoff in DEPTHS:
                            observed[f"family_at_{cutoff}"] += rank is not None and rank <= cutoff
                        candidate = reserve(original, choices, ranking) if mode in layers and len(original) >= 8 else None
                        shortlist = description[:8] if mode == "description_lexical" else original[:8]
                        if candidate is not None:
                            shortlist = original[:7] + [candidate]
                        observed["shortlist_changes"] += candidate is not None
                        observed["leaf_at_8"] += expected in shortlist
                        observed["new_leaf_at_8"] += expected in shortlist and expected not in original[:8]
                        observed["lost_leaf_at_8"] += expected not in shortlist and expected in original[:8]
                        observed["new_family_at_8"] += rank is not None and rank <= 8 and expected_family not in rankings["lexical"]
                        detail[mode] = {"family_rank": rank, "family_shortlist": ranking[:8],
                                        "candidate": candidate, "shortlist": shortlist}
                    output.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"],
                                             "expected": expected, "lexical_leaf_at_48": expected in original,
                                             "rankings": detail}) + "\n")
                    panel["paired"] += 1
                output.flush()
                current["query_batch_median_seconds"] = median(elapsed)
                publish(f"Comparing lexical and whole-catalog family ranks · {name} {panel['paired']}/{len(eligible)}")
            publish(f"Saved family retrieval measurements for {name}", True)
    complete = (len(current["retrieval_panels"]) == len(spec["panels"])
                and all(panel["paired"] == panel["target"] for panel in current["retrieval_panels"].values()))
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved whole-catalog family ranks and exact-leaf reserve measurements", True)


if __name__ == "__main__":
    main()
