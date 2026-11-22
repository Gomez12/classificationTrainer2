"""Measure identical article-prefix reuse for binary catalog support."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic, perf_counter

from adapter_trials import load_adapter
from archive_trial import reader
from binary_options import BinaryOptions, binary_messages
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from source_family_retrieval_trial import prior_traces


def common_tokens(inputs):
    tokens = [value["input_ids"][0].tolist() for value in inputs]
    end = min(map(len, tokens)) - 1
    common = 0
    for i in range(end):
        word = tokens[0][i]
        if any(other[i] != word for other in tokens[1:]):
            break
        common += 1
    return common


def logits_to_support(logits, options):
    return float(logits[options.yes].max() - logits[options.no].max())


def compare(model, options, evidence, candidates, catalog, cached_first, guard_band):
    prompts = [binary_messages(evidence, {
        "dutch": catalog.labels(leaf, "nl-NL")[1:], "english": catalog.labels(leaf, "en")[2:],
    }) for leaf in candidates]
    queries = [model.encode(prompt) for prompt in prompts]
    size = common_tokens(queries)
    if size < 32 or any(not bool(value["attention_mask"].all()) for value in queries):
        raise ValueError("The article prompts do not share a safe exact prefill")
    def ordinary():
        begin = perf_counter()
        scores = {leaf: logits_to_support(model.model(**value, use_cache=False, logits_to_keep=1).logits[0, -1], options)
                  for leaf, value in zip(candidates, queries, strict=True)}
        return scores, perf_counter() - begin

    def cached():
        begin = perf_counter()
        saved = model.model(input_ids=queries[0]["input_ids"][:, :size], use_cache=True, logits_to_keep=1)
        scores = {}
        for leaf, value in zip(candidates, queries, strict=True):
            out = model.model(input_ids=value["input_ids"][:, size:], past_key_values=deepcopy(saved.past_key_values),
                              use_cache=True, logits_to_keep=1)
            scores[leaf] = logits_to_support(out.logits[0, -1], options)
        ordered = sorted(scores.values(), reverse=True)
        near_cutoff = any(abs(value - options.review_score) <= guard_band for value in ordered)
        near_tie = ordered[0] - ordered[1] <= 2 * guard_band
        fallback = bool(guard_band and (near_cutoff or near_tie))
        if fallback:
            scores, _ = ordinary()
        return scores, perf_counter() - begin, fallback

    with model.torch.inference_mode():
        if cached_first:
            (second, cached_seconds, fallback), (first, full_seconds) = cached(), ordinary()
        else:
            (first, full_seconds), (second, cached_seconds, fallback) = ordinary(), cached()
    return first, second, full_seconds, cached_seconds, size, fallback


def earlier_sample(spec, archive, folder, number):
    prior = archive["rounds"][number - 1]
    if number >= spec["round"] or prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("The earlier timing sample must have a complete Teacher review")
    trace = prior["diagnostics"]
    source = (ROOT / trace["path"]).resolve()
    if not source.is_relative_to(folder.resolve()) or digest(source) != trace["sha256"]:
        raise ValueError("The prior timing sample changed")
    rows = list(read_jsonl(source))
    if len({row["group"] for row in rows}) != prior["binary_prefill"]["counts"]["scored_articles"]:
        raise ValueError("The earlier timing sample repeats or omits independent groups")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "release_eligible": False, "binary_prefill": {}}
    timings = {"ordinary": [], "cached": []}
    measurements = Counter()

    def publish(phase):
        data = {"counts": measurements,
                "median_seconds": {key: median(values) for key, values in timings.items() if values},
                "total_seconds": {key: sum(values) for key, values in timings.items() if values}}
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), binary_prefill=data, peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying the full-score article comparator and pinned verifier")
    prior = prior_traces(spec, archive, folder)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed reference has changed")
    package = "binary_prefill_trial_runtime"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    model.model = load_adapter(ROOT, model.model, spec["support_adapter"])
    options = BinaryOptions(model, spec["cutoff"])
    result["device"] = model.device
    complete = True
    excluded_round = spec.get("prefill_exclude_round")
    excluded = ({row["group"] for row in earlier_sample(spec, archive, folder, excluded_round)}
                if excluded_round else set())
    if spec.get("prefill_replay_flips_from") and excluded:
        raise ValueError("A regression replay and a fresh timing draw use separate group rules")
    replay = None
    if previous := spec.get("prefill_replay_flips_from"):
        replay = {(row["suite"], row["id"]) for row in earlier_sample(spec, archive, folder, previous)
                  if row["changed_support"]}
        if not replay or {suite for suite, _ in replay} != spec["prefill_sample"].keys():
            raise ValueError("A regression replay must cover all recorded score flips")
    result["previous_timing_groups_excluded"] = len(excluded)
    guard = spec.get("prefill_guard_band", 0.0)
    if not 0 <= guard <= 1:
        raise ValueError("The numeric guard band must be between zero and one")
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, quota in spec["prefill_sample"].items():
            panel = spec["panels"][suite]
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            eligible = [row for row in rows if row["group"] not in excluded
                        and len(prior[suite, row["id"]]["candidates"]) == 8
                        and prior[suite, row["id"]]["model_seconds"] is not None]
            if replay is not None:
                eligible = [row for row in eligible if (suite, row["id"]) in replay]
                if len(eligible) != quota:
                    raise ValueError("A known changed score is missing from the regression replay")
            selected = sorted(eligible, key=lambda row: sha256(f"{spec['sample_seed']}/{row['id']}".encode()).digest())[:quota]
            if len(selected) != quota:
                raise ValueError("The bounded sample lacks enough semantic comparisons")
            for row in selected:
                if monotonic() >= args.deadline - 30:
                    complete = False
                    break
                product = products[row["id"]]
                saved = prior[suite, row["id"]]
                if (saved["group"], saved["expected"]) != (row["group"], row["expected"]):
                    raise ValueError("The original article comparison changed")
                leaves = saved["candidates"]
                first, second, base_time, cached_time, shared, fallback = compare(
                    model, options, product.evidence, leaves, engine.catalog,
                    cached_first=bool(measurements["scored_articles"] % 2), guard_band=guard)
                timings["ordinary"].append(base_time)
                timings["cached"].append(cached_time)
                differences = {key: abs(first[key] - second[key]) for key in leaves}
                measurements["largest_score_change"] = max(measurements["largest_score_change"], max(differences.values()))
                flat = [leaf for leaf in leaves if (first[leaf] >= options.review_score) != (second[leaf] >= options.review_score)]
                measurements["changed_support_decisions"] += len(flat)
                measurements["full_score_fallbacks"] += fallback
                measurements["different_first_choice"] += max(first, key=first.get) != max(second, key=second.get)
                measurements["scored_articles"] += 1
                measurements["matched_proposals"] += len(leaves)
                output.write(json.dumps({"suite": suite, "id": row["id"], "group": row["group"],
                                         "shared_tokens": shared, "uncached_seconds": base_time,
                                         "cached_seconds": cached_time, "largest_score_delta": max(differences.values()),
                                         "changed_support": flat, "full_score_fallback": fallback}) + "\n")
                output.flush()
                if measurements["scored_articles"] % 2 == 0:
                    publish(f"Compared matched candidate scores for {measurements['scored_articles']} articles")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved measured verifier timing and numeric parity")


if __name__ == "__main__":
    main()
