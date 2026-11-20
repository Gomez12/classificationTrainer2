"""Compare frozen catalog candidate rankings with and without contrastive LFM3 weights."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic, perf_counter

from adapter_trials import load_adapter
from archive_trial import reader
from breadth_trial import load_panel
from embedding_trial import rank
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from train_retrieval_adapter import article_text, embeddings, leaf_text


def encode_pair(model, texts, maximum):
    with model.torch.inference_mode():
        with model.model.disable_adapter():
            before = embeddings(model, texts, maximum, adapted=model.model).cpu()
        after = embeddings(model, texts, maximum, adapted=model.model).cpu()
    return {"base": before, "adapted": after}


def code_rank(paths, candidate_vectors, query, protected):
    if not paths:
        return [], []
    scores = {path: float(candidate_vectors[path] @ query) for path in paths}
    dense = rank(paths, scores)
    retained = paths[:protected]
    return dense, retained + [path for path in dense if path not in retained]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=25)
    controls = spec["embedding_controls"]
    top = controls["cutoffs"]
    stats = defaultdict(lambda: defaultdict(Counter))
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "retrieval_panels": {}, "retrieval_metrics": stats}
    latest = 0.0
    measured_batches = []

    def available():
        return monotonic() < args.deadline - 25 and datetime.now(timezone.utc) < deadline

    def publish(phase, force=False):
        nonlocal latest
        if not force and monotonic() - latest < 10:
            return
        latest = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss,
                      paired_encoding_batch_median_seconds=median(measured_batches) if measured_batches else None)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying exact model, catalog and learned retrieval weights", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    package = "contrastive_retrieval_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    model, catalog = classifier.model, classifier.catalog
    model.tokenizer.padding_side = "right"
    model.model = load_adapter(ROOT, model.model, spec["adapter"])
    result.update(device=model.device, learned_adapter=spec["adapter"], standalone_bundle={
        "release_id": manifest["release_id"], "manifest_sha256": digest(bundle / "manifest.json"),
        "path": bundle.relative_to(ROOT).as_posix(),
    })
    representations = {"base": {}, "adapted": {}}
    complete = True

    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, descriptor in spec["panels"].items():
            rows, products = load_panel(descriptor, spec["sample_seed"], parse, classifier, manifest, folder)
            cases, unique = [], set()
            for row in rows:
                exact = row["expected"]
                if not exact:
                    continue
                product = products[row["id"]]
                paths = [path for path, _ in classifier.search.retrieve(product.evidence, controls["pool"], product.language)]
                text = {path: leaf_text(catalog, path, product.language) for path in paths}
                unique.update(text.values())
                cases.append((row, product, paths, text))
            panel = {
                "eligible": len(cases), "scored": 0, "target": len(cases), "paired": 0,
                "groups": len({row["group"] for row, *_ in cases}), "families": len({
                    row["expected"].rsplit("/", 1)[0] for row, *_ in cases
                }), "options": len(unique),
                "evidence_kind": "native provisional" if descriptor.get("native_review") else "synthetic development",
            }
            result["retrieval_panels"][name] = panel
            new = sorted(unique - representations["base"].keys(), key=lambda value: (len(value), value))
            for start in range(0, len(new), controls["catalog_batch"]):
                if not available():
                    complete = False
                    break
                chunk = new[start:start + controls["catalog_batch"]]
                began = perf_counter()
                encoded = encode_pair(model, chunk, controls["token_limit"])
                measured_batches.append(perf_counter() - began)
                for arm, values in encoded.items():
                    representations[arm].update(zip(chunk, values, strict=True))
                publish(f"Encoding paired catalog options · {name} · {min(start + len(chunk), len(new))}/{len(new)}")
            if not complete:
                break
            for start in range(0, len(cases), controls["query_batch"]):
                if not available():
                    complete = False
                    break
                chunk = cases[start:start + controls["query_batch"]]
                encoded = encode_pair(model, [article_text(product.evidence) for _, product, *_ in chunk],
                                      controls["token_limit"])
                for index, (row, _, paths, text) in enumerate(chunk):
                    expected = row["expected"]
                    hierarchy = expected.rsplit("/", 1)[0]
                    rankings = {"lexical": paths}
                    for arm, queries in encoded.items():
                        options = {path: representations[arm][label] for path, label in text.items()}
                        rankings[f"{arm}_dense"], rankings[f"{arm}_reserve"] = code_rank(
                            paths, options, queries[index], controls["protected"]
                        )
                    panel["scored"] += 1
                    panel["paired"] += 1
                    panel["within_pool"] = panel.get("within_pool", 0) + (expected in paths)
                    for arm, ranking in rankings.items():
                        row_stats = stats[name][arm]
                        row_stats["eligible"] += 1
                        for cutoff in top:
                            row_stats[f"leaf_at_{cutoff}"] += expected in ranking[:cutoff]
                            row_stats[f"family_at_{cutoff}"] += any(
                                path.rsplit("/", 1)[0] == hierarchy for path in ranking[:cutoff]
                            )
                    output.write(json.dumps({
                        "suite": name, "id": row["id"], "group": row["group"], "expected": expected,
                        "rankings": {arm: ranked[:max(top)] for arm, ranked in rankings.items()},
                    }) + "\n")
                output.flush()
                publish(f"Comparing fixed-pool rankings · {name} · {panel['scored']}/{panel['eligible']}")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved comparative candidate recall measurements", True)


if __name__ == "__main__":
    main()
