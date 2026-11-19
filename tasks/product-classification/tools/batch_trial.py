"""Measure standalone LFM3 choice batching against single-record inference."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from build_archive_candidate import ROOT, TASK
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from title_trial import predicted


@dataclass
class ChoiceRequest:
    conversation: list
    count: int
    scores: dict


class CaptureChoices:
    def __init__(self, model):
        self.model = model
        self.request = None

    def choose(self, conversation, count):
        scores, duration = self.model.choose(conversation, count)
        self.request = ChoiceRequest(conversation, count, scores)
        return scores, duration


class ReplayChoice:
    def __init__(self):
        self.request = self.scores = None

    def choose(self, conversation, count):
        if self.request is None or (conversation, count) != (self.request.conversation, self.request.count):
            raise ValueError("Batched inference changed the model conversation")
        return self.scores, 0.0


def batched_scores(model, requests):
    """Get only the answer-position logits for independently left-padded prompts."""
    torch = model.torch
    encoded = model.tokenizer.apply_chat_template(
        [request.conversation for request in requests], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt", padding=True,
    ).to(model.device)
    mask = encoded["attention_mask"]
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode():
        raw = model.model(**encoded, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1]
        options = tuple(model.tokens)
        choice_scores = torch.stack([raw[:, model.tokens[option]].amax(-1) for option in options], dim=-1).tolist()
    return [{option: score for option, score in zip(options, values) if option in request.scores}
            for request, values in zip(requests, choice_scores, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    limit = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=22)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "batch_performance": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 22 and datetime.now(timezone.utc) < limit

    def checkpoint(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    checkpoint("Verifying model and loading paired performance inputs", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    parse = reader(bundle, "batch_trial_runtime")
    classifier = import_module("batch_trial_runtime.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    model = classifier.model
    if model.tokenizer.pad_token_id is None:
        raise ValueError("The pinned tokenizer has no padding token")
    current["device"] = model.device
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": digest(bundle / "manifest.json")}
    sizes = spec["batch_sizes"]
    if not sizes or sizes != sorted(set(sizes)) or any(not 2 <= size <= 8 for size in sizes):
        raise ValueError("Expected distinct ascending batch sizes from 2 through 8")
    work = []
    for suite, panel in spec["panels"].items():
        if not available():
            break
        rows, products = load_panel(panel, spec["sample_seed"], parse, classifier, manifest, folder)
        if len(rows) != panel["count"]:
            raise ValueError("The performance panel is smaller than predeclared")
        work.extend((suite, row, products[row["id"]]) for row in rows)
        checkpoint(f"Prepared {len(work)} performance inputs")
    intended = sum(panel["count"] for panel in spec["panels"].values())
    reference = current["batch_performance"]["1"] = {"target": intended, "measured": 0, "model_calls": 0,
                                                      "inference_seconds": 0.0, "model_input_seconds": 0.0,
                                                      "outcomes": {}}
    capture = CaptureChoices(model)
    classifier.model = capture
    captured = []
    statuses = Counter()
    for suite, row, product in work:
        if not available():
            break
        capture.request = None
        started = monotonic()
        outcome, _ = classifier.classify(product)
        seconds = monotonic() - started
        reference["inference_seconds"] += seconds
        if outcome["ProductId"] != product.product_id:
            raise ValueError("The reference changed the product identity")
        status, _ = predicted(outcome)
        statuses[status] += 1
        if status == "error":
            raise ValueError("Reference inference failed during batching study")
        captured.append((suite, row, product, outcome, capture.request))
        reference["measured"] += 1
        if capture.request:
            reference["model_calls"] += 1
            reference["model_input_seconds"] += seconds
        reference["outcomes"] = dict(statuses)
        checkpoint(f"Single article scores · {reference['measured']}/{intended}")
    if reference["model_input_seconds"]:
        reference["model_records_per_second"] = reference["model_calls"] / reference["model_input_seconds"]
    ready = [item for item in captured if item[-1] is not None]
    replay = ReplayChoice()
    classifier.model = replay
    diagnostics = folder / f"diagnostics-{number:02}.jsonl"
    original_padding = model.tokenizer.padding_side
    model.tokenizer.padding_side = "left"
    try:
        with diagnostics.open("x", encoding="utf-8") as output:
            for size in sizes:
                if not available():
                    break
                result = current["batch_performance"][str(size)] = {
                    "target": reference["model_calls"], "measured": 0, "model_calls": 0,
                    "inference_seconds": 0.0, "same_outcome": 0, "same_class_status": 0,
                    "largest_option_score_difference": 0.0,
                }
                for offset in range(0, len(ready), size):
                    if not available():
                        break
                    group = ready[offset:offset + size]
                    requests = [record[-1] for record in group]
                    began = monotonic()
                    responses = batched_scores(model, requests)
                    changes = []
                    for (suite, row, product, expected, request), values in zip(group, responses, strict=True):
                        replay.request, replay.scores = request, values
                        observed, _ = classifier.classify(product)
                        original, revised = predicted(expected), predicted(observed)
                        if revised[0] == "error":
                            raise ValueError("Batched inference did not produce a usable result")
                        result["same_outcome"] += observed == expected
                        result["same_class_status"] += revised == original
                        difference = max(abs(score - values[option]) for option, score in request.scores.items())
                        result["largest_option_score_difference"] = max(result["largest_option_score_difference"], difference)
                        if observed != expected:
                            changes.append({"size": size, "suite": suite, "id": row["id"],
                                            "reference": original, "challenger": revised, "label": row["expected"],
                                            "max_score_difference": difference})
                    result["inference_seconds"] += monotonic() - began
                    result["model_calls"] += 1
                    result["measured"] += len(group)
                    for change in changes:
                        output.write(json.dumps(change) + "\n")
                    checkpoint(f"Batch {size} · {result['measured']}/{result['target']}")
                if result["inference_seconds"]:
                    result["model_records_per_second"] = result["measured"] / result["inference_seconds"]
                checkpoint(f"Saved batch size {size}", True)
    finally:
        model.tokenizer.padding_side = original_padding
    complete = (reference["measured"] == intended and reference["model_calls"] > 0
                and all(current["batch_performance"].get(str(size), {}).get("measured") == reference["model_calls"]
                        for size in sizes))
    current.update(status="measured" if complete else "partial", finished_at=now())
    checkpoint("Saved throughput and per-record output comparisons", True)


if __name__ == "__main__":
    main()
