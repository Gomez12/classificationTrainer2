"""Compare exact assistant continuations on the original eight candidate choices."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from string import ascii_uppercase
from time import monotonic, perf_counter

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome
from title_trial import predicted


class PrefixChoice:
    """Score the same choices in one or two positions without changing retrieval."""

    def __init__(self, model, answer_prefix):
        self.model = model
        self.answer_prefix = answer_prefix
        self.tokens = {letter: model.tokenizer.encode(f" {letter}", add_special_tokens=False)
                       for letter in ascii_uppercase[:12] + "X"}
        if any(len(value) != 1 for value in self.tokens.values()):
            raise ValueError("The pinned tokenizer does not encode each continuation as a single token")
        self.balanced = False
        self.cache = {}
        self.last_scores = {}

    def ordered_scores(self, conversation, letters):
        model = self.model
        request = [*conversation, {"role": "assistant", "content": self.answer_prefix}]
        encoded = model.tokenizer.apply_chat_template(
            request, tokenize=True, continue_final_message=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        start = perf_counter()
        with model.torch.inference_mode():
            indices = [self.tokens[letter][0] for letter in letters]
            values = model.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1, indices].tolist()
        if not all(isfinite(value) for value in values):
            raise ValueError("Non-finite model choice score")
        return dict(zip(letters, values, strict=True)), perf_counter() - start

    def choose(self, conversation, count):
        letters = ascii_uppercase[:count] + "X"
        key = tuple((item["role"], item["content"]) for item in conversation), count
        if key not in self.cache:
            self.cache[key] = self.ordered_scores(conversation, letters)
        first, seconds = self.cache[key]
        if not self.balanced:
            self.last_scores = first.copy()
            return first.copy(), seconds
        message = conversation[-1]
        payload = json.loads(message["content"])
        options = payload["options"]
        if len(options) != count or [option["option"] for option in options] != list(letters[:-1]):
            raise ValueError("Expected the same ordered catalog choices from the sealed runtime")
        payload["options"] = [{**option, "option": letter}
                              for letter, option in zip(letters[:-1], reversed(options), strict=True)]
        separators = (", ", ": ") if message["content"].startswith('{"product": ') else (",", ":")
        content = json.dumps(payload, ensure_ascii=False, separators=separators)
        content = content.replace("<", "\\u003c").replace(">", "\\u003e")
        reverse, duration = self.ordered_scores([*conversation[:-1], {**message, "content": content}], letters)
        aligned = {letter: fmean((first[letter], reverse[other])) for letter, other in zip(
            letters, letters[:-1][::-1] + "X", strict=True)}
        self.last_scores = aligned.copy()
        return aligned, seconds + duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    controls = spec["shortlist_prefix"]
    prior = progress["rounds"][controls["source_round"] - 1]
    if (prior["diagnostics"]["sha256"] != controls["trace_sha256"]
            or prior["standalone_bundle"] != controls["bundle"]):
        raise ValueError("The primary option observations changed")
    frozen = measured_rows(folder, prior, arm="reference")
    descriptor = controls["bundle"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The ordinary runtime differs from the observed comparator")
    manifest = verify(bundle)
    namespace = "full_shortlist_prefix_runtime"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != prior["device"]:
        raise ValueError("The compared inference routes must use the same platform")
    engine.prefix_options = import_module(f"{namespace}.prefix_cache_options").PrefixCacheOptions(engine.model)
    engine.prefix_options.enabled = False
    scorer = PrefixChoice(engine.model, controls["answer_prefix"])
    engine.model.choose = scorer.choose
    timing, chosen_positions = defaultdict(list), defaultdict(Counter)
    quality, panels, transitions = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter)
    count = Counter()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": engine.model.device, "standalone_bundle": descriptor, "release_eligible": False}
    path = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"

    def publish(phase):
        result.update(phase=phase, updated_at=now(), shortlist_prefix={
            "counts": count, "quality": quality, "panels": panels, "transitions": transitions,
            "positions": chosen_positions, "median_model_seconds": {key: median(value) for key, value in timing.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(path, progress, result)

    publish("Comparing one-order and position-balanced continuations with archived reference results")
    last = monotonic()
    groups = set()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for name, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 24:
                    result["status"] = "partial"
                    publish("Saved the completed three-way classification comparisons")
                    return
                primary = frozen[name, row["id"]]
                if any(primary[k] != row[k] for k in ("expected", "group", "validation_status")):
                    raise ValueError("Current article does not match the frozen evaluation evidence")
                count["articles"] += 1
                groups.add(row["group"])
                count["groups"] = len(groups)
                results = {"reference": primary}
                scorer.cache.clear()
                product = products[row["id"]]
                for mode in ("prefixed", "balanced"):
                    scorer.balanced = mode == "balanced"
                    scorer.last_scores = {}
                    classified, info = engine.classify(product)
                    status, label = predicted(classified)
                    if info["candidates"] != primary["candidates"]:
                        raise ValueError("The prefix experiment changed candidate retrieval")
                    results[mode] = {**primary, "prediction": label, "status": status,
                                     "model_seconds": info["model_seconds"], "raw_scores": scorer.last_scores,
                                     "margin": info["margin"], "model_choice": info["model_choice"]}
                for arm, observed in results.items():
                    count_outcome(quality[arm], observed)
                    count_outcome(panels[name][arm], observed)
                    if observed["model_seconds"] is not None:
                        timing[arm].append(observed["model_seconds"])
                        issued = observed["prediction"]
                        if issued in primary["candidates"]:
                            chosen_positions[arm][primary["candidates"].index(issued) + 1] += 1
                    if arm != "reference" and observed["expected"]:
                        expected = observed["expected"]
                        before, after = primary["prediction"] == expected, observed["prediction"] == expected
                        transitions[arm]["gained"] += after and not before
                        transitions[arm]["lost"] += before and not after
                trace.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"],
                                        "expected": row["expected"], "validation_status": row["validation_status"],
                                        "options": primary["candidates"],
                                        "arms": {arm: {key: observed[key] for key in
                                               ("status", "prediction", "margin", "model_seconds")
                                               + (("raw_scores", "model_choice") if arm != "reference" else ())}
                                                 for arm, observed in results.items()}}) + "\n")
                if monotonic() - last >= 15:
                    last = monotonic()
                    trace.flush()
                    publish(f"Compared {count['articles']} articles with identical official options")
    result.update(status="measured", finished_at=now())
    publish("Saved matched exact, review, candidate position and inference metrics")


if __name__ == "__main__":
    main()
