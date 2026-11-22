"""Test whether a fitted local model discovers missing official catalog options."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from adapter_trials import load_adapter
from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from query_reformulation import query_messages


class CatalogLabels:
    def __init__(self, nodes, leaves, tokenize, end, limit):
        self.children = defaultdict(set)
        self.labels = defaultdict(list)
        self.end = end
        unknown = tuple(tokenize("UNKNOWN", add_special_tokens=False))
        self.labels[unknown] = []
        self.omitted = 0
        for path in leaves:
            raw = nodes[path].get("en")
            sequence = tuple(tokenize(raw, add_special_tokens=False)) if raw else ()
            if not 0 < len(sequence) <= limit or end in sequence or sequence == unknown:
                self.omitted += 1
                continue
            self.labels[sequence].append(path)
        for sequence in self.labels:
            for offset, token in enumerate((*sequence, end)):
                self.children[sequence[:offset]].add(token)
        self.allowed_tokens = {prefix: sorted(tokens) for prefix, tokens in self.children.items()}

    def allowed(self, prefix):
        return self.allowed_tokens.get(tuple(prefix), [self.end])

    def choices(self, completed):
        known = []
        for row in completed:
            if self.end not in row:
                continue
            prefix = tuple(row[:row.index(self.end)])
            paths = self.labels.get(prefix, ())
            if len(paths) == 1 and paths[0] not in known:
                known.append(paths[0])
        return known


def generate(model, lexicon, evidence, beams, seconds):
    inputs = model.encode(query_messages(evidence))
    prompt_size = inputs["input_ids"].shape[1]

    def allowed(_, ids):
        return lexicon.allowed(ids[prompt_size:].tolist())

    with model.torch.inference_mode():
        output = model.model.generate(**inputs, use_cache=True, do_sample=False, temperature=None, top_k=None,
                                      num_beams=beams, num_return_sequences=beams, early_stopping=True,
                                      max_new_tokens=27, max_time=seconds, prefix_allowed_tokens_fn=allowed,
                                      eos_token_id=lexicon.end)
    return lexicon.choices(output[:, prompt_size:].cpu().tolist())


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
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "catalog_label_retrieval": {}}

    def publish(phase):
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Loading the verified language model and official English catalog labels")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The catalog inference bundle changed")
    package = "catalog_label_retrieval_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    model, catalog = classifier.model, classifier.catalog
    search_type = import_module(f"{package}.machine_function_search").MachineFunctionSearch
    search = search_type(catalog, classifier.search)
    rows, products = load_panel(spec["panel"], spec["sample_seed"], parse, classifier, manifest, folder)
    if len(rows) != spec["panel"]["count"] or spec["panel"]["split"] != "Golden Synthetic development":
        raise ValueError("This retrieval probe requires the full disjoint development panel")
    training = TASK / "datasets/syntheticdata" / (identifier(spec["training_dataset"]) + ".jsonl")
    if digest(training) != spec["adapter"]["dataset_sha256"]:
        raise ValueError("The older query training dataset changed")
    fitted_rows = read_jsonl(training)
    fit_families = {row["expected"].rsplit("/", 1)[0] for row in fitted_rows if row["expected"]}
    fitted_keys = {row["evidence_key"] for row in fitted_rows}
    if (fit_families & {row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}
            or fitted_keys & {row["evidence_key"] for row in rows}):
        raise ValueError("The chosen panel overlaps trained catalog families")
    model.model = load_adapter(ROOT, model.model, spec["adapter"])
    end, = model.model.generation_config.eos_token_id
    lexicon = CatalogLabels(catalog.nodes, catalog.leaves, model.tokenizer.encode, end, 26)
    result.update(device=model.device, official_label_sequences=len(lexicon.labels) - 1,
                  omitted_catalog_leaves=lexicon.omitted)
    scores = defaultdict(Counter)
    result["catalog_label_retrieval"] = scores
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for row in rows:
            if monotonic() >= args.deadline - 45 or datetime.now(timezone.utc) >= wall - timedelta(seconds=30):
                complete = False
                break
            product = products[row["id"]]
            expected = row["expected"]
            original = [path for path, _ in search.retrieve_product(product, 8)]
            for arm in ("reference", "fitted"):
                started = monotonic()
                context = model.model.disable_adapter() if arm == "reference" else nullcontext()
                with context:
                    suggestions = generate(model, lexicon, product.evidence, spec["beams"], 12.0)
                if any(path not in catalog.nodes or path.count("/") != 3 for path in suggestions):
                    raise ValueError("A decoded candidate is outside the pinned official catalog")
                reserve = next((path for path in suggestions if path not in original[:7]), None)
                joined = (original[:7] + [reserve]) if reserve else original
                counts = scores[arm]
                counts["records"] += 1
                counts["eligible"] += bool(expected)
                counts["reference_at_8"] += expected in original
                counts["generated_exact"] += expected in suggestions
                counts["merged_at_8"] += expected in joined
                counts["control_suggestion"] += not expected and bool(suggestions)
                counts["nonempty"] += bool(suggestions)
                output.write(json.dumps({"id": row["id"], "group": row["group"], "arm": arm,
                                         "expected": expected, "original": original, "suggestions": suggestions,
                                         "merged": joined, "seconds": monotonic() - started}) + "\n")
            output.flush()
            if scores["reference"]["records"] % 4 == 0:
                publish(f"Compared {scores['reference']['records']}/{len(rows)} fixed articles")
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved matched official-label retrieval results")


if __name__ == "__main__":
    main()
