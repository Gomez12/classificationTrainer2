"""Score held-out role reversals with identical options for both articles."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from role_contrast_audit_trial import corpus, paired_roles


def verified_role_trace(folder, source, session):
    registered = next(row for row in session["rounds"] if row["round"] == source["round"])
    trace = folder / f"diagnostics-{source['round']:02}.jsonl"
    if not trace.is_file():
        archive = TASK / "experiments/artifacts" / f"{identifier(session['session'])}-role-contrast"
        trace = archive / trace.name
    if (registered["status"] != "measured" or not registered.get("teacher_review")
            or registered["diagnostics"]["sha256"] != source["sha256"] or digest(trace) != source["sha256"]):
        raise ValueError("Select a fully measured and reviewed role contrast trace")
    return list(read_jsonl(trace))


def randomized_options(entry, seed, catalog):
    options = entry["common_options"].copy()
    if (len(set(options)) != len(options) or not set(entry["targets"]) <= set(options)
            or any(path.count("/") != 3 or path not in catalog.nodes for path in options)):
        raise ValueError("A role contrast option is outside the frozen catalog")
    Random(f"{seed}:{entry['group']}").shuffle(options)
    return options


def paired_adapters(spec, session, model, reused):
    names = {"reference": None, **spec.get("adapters", {})}
    previous = {row["round"]: row for row in session["rounds"]}
    for name, entry in names.items():
        if entry is None:
            continue
        earlier = previous[entry["round"]]
        weights = entry["checkpoint"]
        directory = verified_adapter_directory(ROOT, weights)
        final = earlier["adapter"]
        if (not earlier.get("teacher_review") or earlier["reference"] != spec["reference"]
                or final["dataset_sha256"] != weights["dataset_sha256"]
                or directory.parent != (ROOT / final["path"]).resolve().parent
                or directory.name != f"step-{weights['steps']:03}"
                or not 0 < weights["steps"] <= final["steps"]):
            raise ValueError("This adapter does not belong to a reviewed comparable training run")
        if name in reused:
            continue
        if not hasattr(model.model, "peft_config"):
            model.model = load_adapter(ROOT, model.model, weights, name)
        else:
            model.model.load_adapter(directory, name, local_files_only=True, is_trainable=False)
    if len(names) < 2:
        raise ValueError("A matching reference and at least one fitted model are required")
    return names


def archived_role_scores(spec, folder, session, device, checksum):
    if not (source := spec.get("recorded_arms")):
        return {}, set()
    previous = next(row for row in session["rounds"] if row["round"] == source["round"])
    config = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{source['round']:02}.json")
    fingerprints = ("bundle", "reference", "catalog_version", "models", "sample_seed", "python_hash_seed",
                    "role_trace", "development_roles")
    if (source["round"] >= spec["round"] or previous["device"] != device
            or previous["standalone_bundle"]["manifest_sha256"] != checksum
            or any(config[key] != spec[key] for key in fingerprints)):
        raise ValueError("Previous role scores have a different evaluation scope, model or device")
    for name in ("tools/golden_inputs.py", "tools/role_contrast_audit_trial.py"):
        if config["implementations"][name] != spec["implementations"][name]:
            raise ValueError("The role evaluation parser changed")
    archives = set(source["arms"])
    available = {"reference", *spec["adapters"]}
    if (not archives or not archives <= available or archives == available
            or any(config["adapters"].get(arm) != spec["adapters"].get(arm) for arm in archives)):
        raise ValueError("The archived role arms have different checkpoint fingerprints")
    observations = {}
    for row in verified_role_trace(folder, source, session):
        if row["arm"] not in archives:
            continue
        key = (row["arm"], row["id"])
        if key in observations or row.get("replayed") or row["model_seconds"] is None:
            raise ValueError("Role replay requires full, fresh original measurements")
        observations[key] = row
    if len(observations) != spec["development_roles"]["records"] * len(archives):
        raise ValueError("An archived role arm is missing article scores")
    return observations, archives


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
    scores = defaultdict(Counter)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "role_contrast_scores": scores}
    last = 0.0

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        current.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Preparing the fixed-role contrast and local model", True)
    panel = spec["development_roles"]
    rows = corpus(panel, TASK / "datasets/checkdata/goldensynthetic")
    entries = {row["group"]: row for row in verified_role_trace(folder, spec["role_trace"], session)
               if row["split"] == "development"}
    groups = list(paired_roles(rows))
    if len(entries) != len(groups):
        raise ValueError("The archived contrast must cover every development group")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The diagnostic model must use the same sealed runtime")
    package = "role_contrast_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    semantic = import_module(f"{package}.semantic")
    with TemporaryDirectory(dir=folder) as temporary:
        products = supplier_products(rows, Path(temporary), parse)
    controls = {row["group"]: row for row in rows if row["expected"] is None}
    if len(controls) != sum(row["expected"] is None for row in rows):
        raise ValueError("Expected at most one insufficient product per contrast group")
    classifier.warm()
    model = classifier.model
    saved, archives = archived_role_scores(spec, folder, session, model.device, checksum)
    arms = paired_adapters(spec, session, model, archives)
    current.update(device=model.device, role_contrast_dataset=panel,
                   standalone_bundle={"release_id": manifest["release_id"], "manifest_sha256": checksum})
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for first, second, _ in groups:
            if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall:
                complete = False
                break
            group = first["group"]
            entry = entries[group]
            ids = [row["id"] for row in (first, second)]
            if entry["ids"] != ids or entry["targets"] != [row["expected"] for row in (first, second)]:
                raise ValueError("The development contrast no longer matches its measured input")
            options = randomized_options(entry, spec["sample_seed"], classifier.catalog)
            letters = dict(zip(options, semantic.CHOICES))
            variants = [first, second]
            if control := controls.get(group):
                variants.append(control)
            for arm in arms:
                reused = arm in archives
                context = model.model.disable_adapter() if arm == "reference" and not reused else nullcontext()
                if arm != "reference" and not reused:
                    model.model.set_adapter(arm, inference_mode=True)
                raw, correct = [], []
                with context:
                    for row in variants:
                        product = products[row["id"]]
                        if reused:
                            prior = saved[arm, row["id"]]
                            if (prior["target"], prior["group"], prior["options"]) != (row["expected"], group, options):
                                raise ValueError("The recorded role scores no longer match the specimen")
                            logits, elapsed = prior["scores"], None
                            scores[arm]["replayed"] += 1
                        else:
                            prompt = semantic.messages(classifier.instructions, product.evidence, classifier.catalog, options)
                            logits, elapsed = model.choose(prompt, len(options))
                            scores[arm]["calls"] += 1
                        top = max(logits, key=logits.get)
                        prediction = None if top == semantic.ABSTAIN else options[semantic.CHOICES.index(top)]
                        expected = row["expected"]
                        exact = prediction == expected
                        margin = None
                        if expected:
                            opposing = second["expected"] if expected == first["expected"] else first["expected"]
                            margin = logits[letters[expected]] - logits[letters[opposing]]
                            raw.append(margin)
                            correct.append(exact)
                            scores[arm]["exact"] += exact
                            scores[arm]["wrong_eligible"] += bool(prediction and not exact)
                            scores[arm]["role_margin_positive"] += margin > 0
                        else:
                            scores[arm]["controls"] += 1
                            scores[arm]["controls_reviewed"] += prediction is None
                        trace.write(json.dumps({"id": row["id"], "group": group, "language": row["language"], "arm": arm,
                                                "role": row["evidence_case"], "prediction": prediction, "target": expected,
                                                "role_margin": margin, "options": options, "scores": logits,
                                                "model_seconds": elapsed, "replayed": reused}) + "\n")
                scores[arm]["groups"] += 1
                scores[arm]["both_exact"] += all(correct)
                scores[arm]["both_roles_preferred"] += all(margin > 0 for margin in raw)
            trace.flush()
            publish(f"Measured {scores['reference']['groups']}/{len(groups)} matched role groups")
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the shared-option role evidence results", True)


if __name__ == "__main__":
    main()
