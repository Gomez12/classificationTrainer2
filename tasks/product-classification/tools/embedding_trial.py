"""Measure shortlist recall from the pinned LFM3 hidden states."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page


def embed(model, texts, maximum_tokens):
    torch = model.torch
    batch = model.tokenizer(
        texts, padding=True, truncation=True, max_length=maximum_tokens,
        add_special_tokens=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        hidden = model.model.model(**batch, use_cache=False).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
    return pooled.cpu()


def catalog_text(catalog, path, language):
    tags = (catalog.language(language, path), "en")
    labels = {label for tag in tags if tag for label in catalog.labels(path, tag)[1:] if label}
    return " | ".join(sorted(labels))


def rank(paths, scores):
    return sorted(paths, key=lambda path: (-scores[path], path))


def compare(paths, query, representations, torch):
    lexical_order = {path: index for index, path in enumerate(paths, 1)}
    indexed = torch.stack([representations[path] for path in paths])
    center = indexed.mean(0)
    normalized = torch.nn.functional.normalize(indexed - center, dim=1)
    query = torch.nn.functional.normalize(query - center, dim=0)
    similarity = dict(zip(paths, (normalized @ query).tolist(), strict=True))
    dense = rank(paths, similarity)
    by_dense = {path: index for index, path in enumerate(dense, 1)}
    pooled = rank(paths, {path: 1 / (12 + lexical_order[path]) + 1 / (12 + by_dense[path]) for path in paths})
    protected = paths[:4] + [path for path in pooled if path not in paths[:4]]
    return {"lexical": paths, "hidden_state": dense, "reciprocal_fusion": pooled, "protected_fusion": protected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    number = spec["round"]
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "retrieval_panels": {}}
    counts = defaultdict(lambda: defaultdict(Counter))
    retrieval_times, embedding_times = [], []
    configured = spec["embedding"]
    last = 0.0

    def available():
        return (monotonic() < args.deadline - 25
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=25))

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 12:
            return
        last = monotonic()
        result.update(phase=phase, updated_at=now(), retrieval_metrics=counts,
                      retrieval_median_seconds=median(retrieval_times) if retrieval_times else None,
                      query_embedding_batch_median_seconds=median(embedding_times) if embedding_times else None,
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Loading the pinned catalogue and LFM3 checkpoint", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    parse_file = reader(bundle, "embedding_trial_runtime")
    classifier = import_module("embedding_trial_runtime.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    model = classifier.model
    model.tokenizer.padding_side = "right"
    result["device"] = model.device
    result["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                   "manifest_sha256": digest(bundle / "manifest.json")}
    look_at = tuple(configured["ranks"])
    full = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as diagnostics:
        for name, panel in spec["panels"].items():
            if not available():
                full = False
                break
            rows, products = load_panel(panel, spec["sample_seed"], parse_file, classifier, manifest, folder)
            if len(rows) != panel["count"]:
                raise ValueError("The panel count differs from the frozen configuration")
            cases = []
            vocabularies = defaultdict(dict)
            for row in rows:
                if not row["expected"]:
                    continue
                product = products[row["id"]]
                started = monotonic()
                neighbors = classifier.search.retrieve(product.evidence, configured["pool"], product.language)
                retrieval_times.append(monotonic() - started)
                paths = [path for path, _ in neighbors]
                cases.append((row, product, paths))
                for path in paths:
                    if path not in vocabularies[product.language]:
                        vocabularies[product.language][path] = catalog_text(classifier.catalog, path, product.language)
            result["retrieval_panels"][name] = {
                "eligible": len(cases), "scored": 0, "groups": len({row["group"] for row, _, _ in cases}),
                "families": len({row["expected"].rsplit("/", 1)[0] for row, _, _ in cases}),
                "options": sum(map(len, vocabularies.values())),
                "evidence_kind": "native provisional" if panel.get("native_review") else "synthetic regression",
            }
            representations = defaultdict(dict)
            processed = 0
            for language, vocabulary in vocabularies.items():
                ordered = sorted(vocabulary, key=lambda path: (len(vocabulary[path]), path))
                batch = configured["catalog_batch"]
                for index in range(0, len(ordered), batch):
                    if not available():
                        full = False
                        break
                    paths = ordered[index:index + batch]
                    values = embed(model, [vocabulary[path] for path in paths], configured["catalog_tokens"])
                    representations[language].update(zip(paths, values, strict=True))
                    processed += len(paths)
                    option_count = result["retrieval_panels"][name]["options"]
                    publish(f"Encoding catalogue options for {name} · {processed}/{option_count}")
                if not full:
                    break
            if not full:
                break
            batch = configured["query_batch"]
            for index in range(0, len(cases), batch):
                if not available():
                    full = False
                    break
                chunk = cases[index:index + batch]
                started = monotonic()
                values = embed(model, [product.evidence for _, product, _ in chunk], configured["query_tokens"])
                embedding_times.append(monotonic() - started)
                for (row, product, paths), query in zip(chunk, values, strict=True):
                    expected = row["expected"]
                    ranks = compare(paths, query, representations[product.language], model.torch) if paths else {
                        method: [] for method in ("lexical", "hidden_state", "reciprocal_fusion", "protected_fusion")}
                    family = expected.rsplit("/", 1)[0]
                    eligible_counts = result["retrieval_panels"][name]
                    eligible_counts["scored"] += 1
                    eligible_counts["within_pool"] = eligible_counts.get("within_pool", 0) + (expected in paths)
                    compact = {}
                    for method, ranking in ranks.items():
                        counts[name][method]["eligible"] += 1
                        rank_number = ranking.index(expected) + 1 if expected in ranking else None
                        family_rank = next((i for i, path in enumerate(ranking, 1)
                                            if path.rsplit("/", 1)[0] == family), None)
                        for cutoff in look_at:
                            counts[name][method][f"leaf_at_{cutoff}"] += rank_number is not None and rank_number <= cutoff
                            counts[name][method][f"family_at_{cutoff}"] += family_rank is not None and family_rank <= cutoff
                        compact[method] = {"leaf_rank": rank_number, "family_rank": family_rank,
                                           "shortlist": ranking[:max(look_at)]}
                    diagnostics.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"],
                                                  "expected": expected, "rankings": compact}) + "\n")
                diagnostics.flush()
                measured = result["retrieval_panels"][name]["scored"]
                publish(f"Measuring shortlist recall for {name} · {measured}/{len(cases)}")
            if not full:
                break
    result.update(status="measured" if full else "partial", finished_at=now())
    publish("Saved measured candidate recall. No classifications were issued.", True)


if __name__ == "__main__":
    main()
