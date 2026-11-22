"""Score archived adapter proposals with a separate evidence question."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from binary_options import BinaryOptions
from binary_support_trial import match_question
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def classified_alternatives(rows, selection="learned_on_review"):
    if selection not in {"learned_on_review", "model_issued"}:
        raise ValueError("Unknown archived classification selection")
    cases = defaultdict(dict)
    for row in rows:
        arms = cases[row["suite"], row["id"]]
        if row["method"] in arms:
            raise ValueError("Duplicate matched decision")
        arms[row["method"]] = row
    for (suite, identity), arms in cases.items():
        original, learned = (arms[name] for name in ("reference", "challenger"))
        if len(arms) != 2 or any(original[key] != learned[key]
                                 for key in ("group", "expected", "candidates", "validation_status")):
            raise ValueError("Verifier proposals require matched classifiers with identical candidate lists")
        if selection == "model_issued":
            if original["status"] != "classified" or original["model_seconds"] is None:
                continue
            proposed_by = original
        else:
            if original["status"] != "needs_review" or learned["status"] != "classified":
                continue
            proposed_by = learned
        expected, proposed = original["expected"], proposed_by["prediction"]
        if not proposed or proposed not in proposed_by["candidates"]:
            raise ValueError("The classification is absent from its archived candidate list")
        kind = ("exact" if proposed == expected else "wrong" if expected
                else original["validation_status"] or "review")
        yield {"scope": "fresh_native" if original["validation_status"] else "fresh_synthetic",
               "suite": suite, "id": identity, "expected": expected, "alternate": proposed,
               "kind": kind, "margin": proposed_by["margin"]}


def saved_base(spec, archive, folder, bundle_hash, device):
    round_number = spec.get("reuse_base_support_round")
    if round_number is None:
        return {}
    if not 1 <= round_number < spec["round"]:
        raise ValueError("Expected an earlier support-scoring run")
    previous = archive["rounds"][round_number - 1]
    source = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{round_number:02}.json")
    fields = ("reference", "panels", "panel_seed", "proposal_round", "models")
    sources = ("tools/binary_options.py", "tools/binary_support_trial.py", "tools/breadth_trial.py",
               "tools/native_review.py", "tools/archive_trial.py", "tools/golden_inputs.py")
    if (previous["status"] != "measured" or not previous.get("teacher_review")
            or previous["device"] != device or bundle_hash != source["reference"]["manifest_sha256"]
            or any(spec[key] != source[key] for key in fields)
            or spec.get("paired_classification_trace") != source.get("paired_classification_trace")
            or spec.get("proposal_selection") != source.get("proposal_selection")
            or spec.get("proposal_session") != source.get("proposal_session")
            or any(spec["implementations"][name] != source["implementations"][name] for name in sources)):
        raise ValueError("Previous base score scope, model or representation changed")
    descriptor = previous["diagnostics"]
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != descriptor["sha256"]:
        raise ValueError("The earlier support-scoring trace changed")
    saved = {(row["suite"], row["id"]): row for row in read_jsonl(path)}
    if len(saved) != previous["paired_proposals"]:
        raise ValueError("The previous score trace is incomplete")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    proposal_session = identifier(spec.get("proposal_session", spec["session"]))
    proposal_archive = archive
    if proposal_session != spec["session"]:
        proposal_archive = read_json(TASK / "experiments/evaluations" / f"{proposal_session}.json")
        if proposal_archive["status"] != "completed" or not spec.get("paired_classification_trace"):
            raise ValueError("An earlier session must supply a completed paired comparison")
    source = proposal_archive["rounds"][spec["proposal_round"] - 1]
    trace = (ROOT / source["diagnostics"]["path"]).resolve()
    if (not source.get("teacher_review") or source["status"] != "measured"
            or source["reference"] != spec["reference"] or not trace.is_relative_to(ROOT / ".artifacts" / proposal_session)
            or digest(trace) != source["diagnostics"]["sha256"]):
        raise ValueError("Archived proposals differ from the reviewed replay")
    proposal_rows = read_jsonl(trace)
    if spec.get("paired_classification_trace"):
        original = read_json(TASK / "experiments/configs" / f"{proposal_session}-{spec['proposal_round']:02}.json")
        if (original["panels"] != spec["panels"] or original["sample_seed"] != spec["panel_seed"]
                or original["models"] != spec["models"] or original["catalog_version"] != spec["catalog_version"]):
            raise ValueError("Proposal review requires the original article panel definitions and seed")
        if len(proposal_rows) != 2 * sum(panel["count"] for panel in spec["panels"].values()):
            raise ValueError("The archived paired proposal population is incomplete")
        proposal_rows = classified_alternatives(proposal_rows, spec.get("proposal_selection", "learned_on_review"))
    proposals = defaultdict(list)
    for row in proposal_rows:
        proposals[row["suite"]].append(row)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The scorer's original release changed")
    package = "selective_support_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    catalog = classifier.catalog
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "metrics": {}, "selective_support": {}, "release_eligible": False}
    samples = defaultdict(lambda: defaultdict(Counter))
    rates = defaultdict(list)

    def publish(phase):
        result.update(phase=phase, updated_at=now(), selective_support=samples,
                      median_model_seconds={arm: median(values) for arm, values in rates.items()})
        write_json(folder / f"result-{spec['round']:02}.json", result)
        page(report, archive, result)

    publish("Loading pinned weights to verify the learned proposals independently")
    classifier.warm()
    model = classifier.model
    model.model = load_adapter(ROOT, model.model, spec["support_adapter"])
    extra_adapters = spec.get("comparison_adapters", {})
    for name, descriptor in extra_adapters.items():
        if name in {"base", "adapter", "default"}:
            raise ValueError("Use a distinct name for an extra verifier")
        directory = verified_adapter_directory(ROOT, descriptor)
        model.model.load_adapter(directory, identifier(name), local_files_only=True, is_trainable=False)
    scorer = BinaryOptions(model, 0)
    result["device"] = model.device
    cached = saved_base(spec, archive, folder, digest(bundle / "manifest.json"), model.device)
    if cached and len(cached) != sum(map(len, proposals.values())):
        raise ValueError("The archived base support predictions cover a different population")
    processed = 0
    complete = True
    with (folder / f"diagnostics-{spec['round']:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, items in proposals.items():
            rows, products = load_panel(spec["panels"][suite], spec["panel_seed"], parse, classifier, manifest, folder)
            rows = {row["id"]: row for row in rows}
            for item in items:
                if monotonic() >= args.deadline - 15:
                    complete = False
                    break
                identity = item["id"]
                case = rows[identity]
                leaf = item["alternate"]
                if item["expected"] != case["expected"] or leaf not in catalog.leaves:
                    raise ValueError("Proposal or reviewed label changed")
                prompt = match_question(products[identity], catalog, [leaf])
                if cached:
                    stored = cached[suite, identity]
                    if (stored["proposed"], stored["expected"], stored["group"]) != (leaf, case["expected"], case["group"]):
                        raise ValueError("The reconstructed proposal differs from its archived base score")
                    base_score, base_seconds = stored["binary_base"], None
                else:
                    with model.model.disable_adapter():
                        base, base_seconds = scorer.choose(prompt, 1)
                    base_score = base["A"]
                model.model.set_adapter("default", inference_mode=True)
                adapter, adapter_seconds = scorer.choose(prompt, 1)
                measured = {"base": (base_score, base_seconds), "adapter": (adapter["A"], adapter_seconds)}
                for name in extra_adapters:
                    model.model.set_adapter(name, inference_mode=True)
                    score, seconds = scorer.choose(prompt, 1)
                    measured[name] = score["A"], seconds
                data = {"scope": item["scope"], "suite": suite, "id": identity, "group": case["group"],
                        "proposed": leaf, "expected": case["expected"], "kind": item["kind"],
                        "choice_margin": item["margin"],
                        **{f"binary_{arm}": score for arm, (score, _) in measured.items()}}
                output.write(json.dumps(data, ensure_ascii=False) + "\n")
                for arm, (score, seconds) in measured.items():
                    if seconds is not None:
                        rates[arm].append(seconds)
                    cohort = samples[item["scope"]]
                    cohort[arm].update([f"seen_{item['kind']}"])
                    for threshold in spec["binary_thresholds"]:
                        if score >= threshold:
                            cohort[arm][f"accepted_{threshold:g}_{item['kind']}"] += 1
                processed += 1
                if processed % 4 == 0:
                    publish(f"Compared support for {processed} proposals")
            output.flush()
            if not complete:
                break
    result.update(status="measured" if complete else "partial", paired_proposals=processed,
                  reused_base=processed if cached else 0)
    publish("Saved independent support for the matched adapter proposals")


if __name__ == "__main__":
    main()
