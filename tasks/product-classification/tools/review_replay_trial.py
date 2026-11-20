"""Replay bounded rescue decisions against recorded classification pairs."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from string import ascii_uppercase
import sys
from time import monotonic

from archive_trial import reader
from article_field_retrieval import series_scope
from breadth_trial import load_panel
from long_trial import ROOT, TASK, page
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from title_trial import quality


MODES = ("reference", "all_review_rescues", "shared_shortlist", "strong_shared_shortlist", "raw_agreement")


def decision(reference, challenger, mode):
    if mode == "reference" or reference["status"] != "needs_review" or challenger["status"] != "classified":
        return reference
    leaf = challenger["prediction"]
    if mode == "all_review_rescues":
        return challenger
    if mode == "shared_shortlist":
        return challenger if leaf in reference["candidates"] else reference
    if mode == "strong_shared_shortlist":
        margin = challenger.get("margin")
        return challenger if leaf in reference["candidates"] and margin is not None and margin >= 2 else reference
    if trace := reference.get("score_trace"):
        choices = {letter: candidate for letter, (candidate, _) in
                   zip(ascii_uppercase, trace["retrieval_scores"])}
        preferred = max(choices, key=trace["raw_scores"].get)
        if choices[preferred] == leaf:
            return challenger
    return reference


def recorded_scope(spec, prior_config, archive, folder):
    for name in ("tools/golden_inputs.py", "tools/native_review.py"):
        if (prior_config["implementations"].get(name) != spec["implementations"].get(name)
                or digest(TASK / name) != spec["implementations"].get(name)):
            raise ValueError("The scope replay input preparation differs from the recorded comparison")
    descriptor = archive["standalone_bundle"]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(descriptor["release_id"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != descriptor["manifest_sha256"]:
        raise ValueError("The scope evaluation must use the original verified parser")
    package = "scope_replay_runtime"
    read = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle)
    result = {}
    for name, panel in prior_config["panels"].items():
        rows, products = load_panel(panel, prior_config["sample_seed"], read, classifier, manifest, folder)
        for row in rows:
            result[(prior_config["round"], name, row["id"])] = series_scope(products[row["id"]].evidence)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number = spec["round"]
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    started = now()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": started, "updated_at": started, "metrics": {}, "device": "cpu",
              "phase": "Validating matched, recorded model outcomes"}
    page(report, session, result)
    pairs, contexts = {}, {}
    scope = spec.get("article_field_scope", False)
    for prior in spec["recorded_pairs"]:
        run = next(entry for entry in session["rounds"] if entry["round"] == prior["round"])
        if run["status"] != "measured" or not run.get("teacher_review"):
            raise ValueError("Replay requires a completed and reviewed comparison")
        descriptor = run["diagnostics"]
        path = (ROOT / descriptor["path"]).resolve()
        if (not path.is_relative_to(folder.resolve())
                or digest(path) != descriptor["sha256"] or descriptor["sha256"] != prior["sha256"]):
            raise ValueError("Archived comparison data changed")
        for row in read_jsonl(path):
            suite = row["suite"]
            key = (prior["round"], suite, row["id"])
            arms = pairs.setdefault(key, {})
            if row["method"] in arms:
                raise ValueError("Duplicate recorded arm output")
            arms[row["method"]] = row
        for suite, panel in run["panels"].items():
            found = sum(key[:2] == (prior["round"], suite) for key in pairs)
            if found != panel["target"] or panel["target"] != panel["paired"]:
                raise ValueError("Replay does not match the complete confirmed panel")
        if scope:
            prior_config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{prior['round']:02}.json")
            contexts.update(recorded_scope(spec, prior_config, run, folder))
    scenarios = defaultdict(lambda: defaultdict(list))
    reasons = defaultdict(lambda: defaultdict(Counter))
    measured = 0
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for (original, suite, key), arms in pairs.items():
            if monotonic() > args.deadline - 15:
                break
            reference, challenger = arms["reference"], arms["challenger"]
            expected, group = reference["expected"], reference["group"]
            if (expected, group, reference["validation_status"]) != (
                    challenger["expected"], challenger["group"], challenger["validation_status"]):
                raise ValueError("Original pair differs in reference label, status or group")
            measured += 1
            if reference["validation_status"] == "unresolved":
                continue
            panel = f"run-{original:02d}/{suite}"
            if scope:
                modes = {"reference": reference, "all_article_fields": challenger}
                modes.update({name: challenger if supported else reference
                              for name, supported in contexts[(original, suite, key)].items()})
            else:
                modes = {mode: decision(reference, challenger, mode) for mode in MODES}
            for mode, selected in modes.items():
                leaf = selected["prediction"]
                scenarios[panel][mode].append((expected, leaf == expected, selected["status"], leaf,
                                               selected["candidates"]))
                if selected is challenger:
                    outcome = "exact_new" if leaf == expected else "incorrect_new"
                    reasons[panel][mode][outcome] += 1
                    output.write(json.dumps({"panel": panel, "mode": mode, "id": key, "group": group,
                                              "expected": expected, "prediction": leaf, "outcome": outcome,
                                              "margin": selected.get("margin")}) + "\n")
    finished = now()
    result.update(status="measured" if measured == len(pairs) else "partial",
                  phase="Saved replay of recorded choices. No new inference was run.",
                  finished_at=finished, updated_at=finished, pairs=measured, rescues=reasons,
                  replay_metrics={name: {mode: quality(rows) for mode, rows in values.items()}
                                  for name, values in scenarios.items()},
                  peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    write_json(folder / f"result-{number:02}.json", result)
    page(report, session, result)


if __name__ == "__main__":
    main()
