"""Trace the sealed classifier once and replay candidate score policies."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from title_trial import predicted, quality


POLICIES = ("normal", "half_lexical", "raw_only", "protected_tail")


class ChoiceRecorder:
    def __init__(self, model):
        self.model = model
        self.scores = None

    def choose(self, conversation, count):
        scores, seconds = self.model.choose(conversation, count)
        self.scores = scores.copy()
        return scores, seconds


def replay(raw, ranked, config, choices, abstain, policy):
    scores = raw.copy()
    scale = config["fusion_lexical_weight"]
    if policy == "half_lexical":
        scale /= 2
    elif policy == "raw_only":
        scale = 0
    top = ranked[0][1]
    floor = ranked[(len(ranked) - 1) // 2][1] if policy == "protected_tail" else 0
    for letter, (_, score) in zip(choices, ranked):
        scores[letter] += scale * (max(score, floor) - top)
    scores[abstain] -= min(config["fusion_abstain_bias_cap"], config["fusion_abstain_bias_scale"] * top)
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    margin = scores[first] - scores[second]
    if first == abstain or margin < config["minimum_model_margin"]:
        return None, first, margin
    return ranked[choices.index(first)][0], first, margin


def reference_trace(spec, session, bundle_hash):
    round_number = spec["reference_diagnostics_round"]
    run = next(item for item in session["rounds"] if item["round"] == round_number)
    side = spec["reference_diagnostics_arm"]
    bundle = run["challenger_bundle"] if side == "challenger" else run["standalone_bundle"]
    if run["status"] != "measured" or not run["teacher_review"] or bundle["manifest_sha256"] != bundle_hash:
        raise ValueError("Expected a complete reference trace for the sealed package")
    descriptor = run["diagnostics"]
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != descriptor["sha256"]:
        raise ValueError("Recorded comparison trace changed")
    with path.open(encoding="utf-8") as source:
        rows = [row for row in map(json.loads, source) if row["method"] == side and row["suite"] in spec["panels"]]
    indexed = {(row["suite"], row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate article in the frozen comparison trace")
    return indexed, descriptor["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "panels": {}, "metrics": {}, "score_diagnostics": {}}
    measures = defaultdict(lambda: defaultdict(list))
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() < last + 10:
            return
        last = monotonic()
        panel_scores = {name: {policy: quality(rows) for policy, rows in scores.items()}
                        for name, scores in measures.items()}
        result.update(phase=phase, updated_at=now(), replay_scores=panel_scores,
                      panel_scores={name: {"reference": scores["normal"], "challenger": scores["half_lexical"]}
                                    for name, scores in panel_scores.items()},
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying the sealed model and recorded comparison", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The selected release changed")
    preceding, comparison_hash = reference_trace(spec, session, fingerprint)
    package = "field_reserve_score_trace_runtime"
    parse_file = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    semantic = import_module(f"{package}.semantic")
    engine = runtime.Classifier(bundle, args.model_dir)
    engine.warm()
    result["device"] = engine.model.device
    engine.model = recorder = ChoiceRecorder(engine.model)
    result["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                   "manifest_sha256": fingerprint}
    result["source_comparison_sha256"] = comparison_hash
    source = folder / f"diagnostics-{number:02}.jsonl"
    with source.open("x", encoding="utf-8") as trace:
        for name, panel in spec["panels"].items():
            if not available():
                break
            rows, products = load_panel(panel, spec["sample_seed"], parse_file, engine, manifest, folder)
            if len(rows) != panel["count"]:
                raise ValueError("The preselected evaluation panel changed")
            eligible = [row for row in rows if row["expected"]]
            scope = {"target": len(rows), "paired": 0, "groups": len({row["group"] for row in rows}),
                     "families": len({row["expected"].rsplit("/", 1)[0] for row in eligible}),
                     "dataset_sha256": panel.get("native_review", panel)["sha256"], "label": panel["label"],
                     "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"],
                     "unresolved": sum(row.get("validation_status") == "unresolved" for row in rows)}
            result["panels"][name] = scope
            counters = result["score_diagnostics"][name] = Counter()
            for row in rows:
                if not available():
                    break
                product = products[row["id"]]
                expected = row["expected"]
                before = preceding[name, row["id"]]
                recorder.scores = None
                output, info = engine.classify(product)
                status, leaf = predicted(output)
                if (status, leaf, info["candidates"], expected, row["group"]) != (
                    before["status"], before["prediction"], before["candidates"], before["expected"], before["group"]
                ):
                    raise ValueError("The trace did not reproduce the previous paired classification")
                counters["reproduced"] += 1
                paths = info["candidates"]
                raw = recorder.scores
                ranked = []
                outcomes = {policy: leaf for policy in POLICIES}
                reason = output["Classification"][0]["Reason"]
                if raw is not None:
                    search = engine.series_search or engine.search
                    limit = len(paths)
                    if hasattr(search, "retrieve_product"):
                        ranked = search.retrieve_product(product, limit)
                    else:
                        ranked = search.retrieve(product.evidence, limit, product.language)
                    if [path for path, _ in ranked] != paths:
                        raise ValueError("The recorded and scored candidate lists differ")
                    counters["semantic_calls"] += 1
                    expected_index = paths.index(expected) if expected in paths else None
                    if expected_index is not None:
                        label = semantic.CHOICES[expected_index]
                        model_choice = max(semantic.CHOICES[:len(paths)], key=raw.get)
                        counters["eligible_exact_offered"] += 1
                        counters["expected_choice_leads_raw_non_review"] += model_choice == label
                        counters["expected_choice_leads_all_raw"] += max(raw, key=raw.get) == label
                        if expected_index >= 4:
                            counters["eligible_exact_in_tail"] += 1
                            counters["tail_exact_leads_raw_non_review"] += model_choice == label
                    protected_review = reason and reason["Code"] not in {"ambiguous_product", "no_supported_candidate"}
                    for policy in POLICIES:
                        candidate, choice, margin = replay(raw, ranked, engine.config, semantic.CHOICES,
                                                           semantic.ABSTAIN, policy)
                        if policy == "normal" and (choice != info["model_choice"] or abs(margin - info["margin"]) > 1e-8):
                            raise ValueError("The original score replay diverged from the sealed classifier")
                        if (candidate and runtime.footwear_host_in_title(product)
                                and candidate.rsplit("/", 1)[0] in runtime.GEOMETRY):
                            candidate = None
                        if candidate and engine.catalog.language("nl-NL", candidate) is None:
                            candidate = None
                        outcomes[policy] = leaf if protected_review else candidate
                    if outcomes["normal"] != leaf:
                        raise ValueError("The normal replay changed the final classification")
                if row.get("validation_status") != "unresolved":
                    for policy, prediction in outcomes.items():
                        final_status = status if prediction == leaf else "classified" if prediction else "needs_review"
                        measures[name][policy].append((expected, prediction == expected, final_status, prediction, paths))
                trace.write(json.dumps({"suite": name, "id": row["id"], "expected": expected, "group": row["group"],
                                        "ranked": ranked, "raw": raw, "outcomes": outcomes, "reason": reason,
                                        "validation_status": row.get("validation_status")}) + "\n")
                scope["paired"] += 1
                publish(f"Tracing candidate scores · {name} {scope['paired']}/{scope['target']}")
            trace.flush()
            publish(f"Saved score diagnostics for {name}", True)
    completed = len(result["panels"]) == len(spec["panels"]) and all(
        item["paired"] == item["target"] for item in result["panels"].values())
    result.update(status="measured" if completed else "partial", finished_at=now())
    publish("Saved the original and replayed score policies", True)


if __name__ == "__main__":
    main()
