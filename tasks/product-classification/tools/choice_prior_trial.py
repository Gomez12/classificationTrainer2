"""Estimate an option-position prior from independent neutral product prompts."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import ROOT, TASK, page
from score_diagnostics_trial import replay
from title_trial import quality
from train import training_inventory


STRENGTHS = {"normal": 0.0, "half_prior": 0.5, "full_prior": 1.0}
NEUTRAL_EVIDENCE = {
    "nl-NL": "Artikelomschrijving ontbreekt.",
    "en": "No product description is available.",
    "fr": "Description de l’article indisponible.",
    "de": "Keine Artikelbeschreibung vorhanden.",
}


def selected_groups(rows, count, rng):
    by_locale = defaultdict(list)
    used = set()
    rng.shuffle(rows)
    for row in rows:
        if row["group"] not in used:
            used.add(row["group"])
            by_locale[row["language"]].append(row)
    quotas = {language: count // len(NEUTRAL_EVIDENCE) for language in NEUTRAL_EVIDENCE}
    chosen = [entry for language, quota in quotas.items() for entry in by_locale[language][:quota]]
    if len(chosen) != count or set(by_locale) - NEUTRAL_EVIDENCE.keys():
        raise ValueError("The neutral prior requires balanced independent groups in the supported languages")
    return chosen


def validated_trace(spec, session, fingerprint):
    number = spec["trace_round"]
    run = next(record for record in session["rounds"] if record["round"] == number)
    config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{number:02}.json")
    if (run["status"] != "measured" or not run["teacher_review"]
            or run["standalone_bundle"]["manifest_sha256"] != fingerprint
            or config["sample_seed"] != spec["trace_seed"] or config["panels"] != spec["panels"]):
        raise ValueError("The recorded score trace does not match this experiment")
    event = run["diagnostics"]
    path = (ROOT / event["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != event["sha256"]:
        raise ValueError("The archived score trace checksum changed")
    with path.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    indexed = {(row["suite"], row["id"]): row for row in rows}
    if len(indexed) != len(rows) or len(rows) != sum(panel["count"] for panel in spec["panels"].values()):
        raise ValueError("The archived score trace is incomplete")
    return indexed, event["sha256"]


def apply_policy(record, strength, offsets, engine, runtime, semantic, product):
    original = record["outcomes"]["normal"]
    if (not record["raw"] or len(record["ranked"]) != len(offsets)
            or (record["reason"] and record["reason"]["Code"] not in
                {"no_supported_candidate", "ambiguous_product"})):
        return original
    raw = {letter: score - strength * offsets.get(letter, 0.0) for letter, score in record["raw"].items()}
    leaf, _, _ = replay(raw, record["ranked"], engine.config, semantic.CHOICES, semantic.ABSTAIN, "normal")
    if leaf and ((runtime.footwear_host_in_title(product) and leaf.rsplit("/", 1)[0] in runtime.GEOMETRY)
                 or engine.catalog.language("nl-NL", leaf) is None):
        return None
    return leaf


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
              "metrics": {}, "panels": {}, "position_prior": {}}
    summary = {}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() < last + 10:
            return
        last = monotonic()
        result.update(phase=phase, updated_at=now(), replay_scores=summary,
                      panel_scores={name: {"reference": scores["normal"], "challenger": scores["full_prior"]}
                                    for name, scores in summary.items()},
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying the pinned model and archived score trace", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed prior model runtime changed")
    trace, trace_sha256 = validated_trace(spec, session, fingerprint)
    package = "choice_prior_runtime"
    parse_file = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    semantic = import_module(f"{package}.semantic")
    search_type = import_module(f"{package}.field_reserve_retrieval").FieldReserveSearch
    engine = runtime.Classifier(bundle, args.model_dir)
    engine.warm()
    result["device"] = engine.model.device
    result["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                   "manifest_sha256": fingerprint}
    result["trace_sha256"] = trace_sha256
    config = spec["calibration"]
    dataset = TASK / "datasets/syntheticdata" / identifier(Path(config["dataset"]).stem)
    dataset = dataset.with_suffix(".jsonl")
    rows, inventory = training_inventory(dataset)
    if inventory["sha256"] != config["sha256"]:
        raise ValueError("The independent synthetic calibration data changed")
    rng = Random(spec["sample_seed"])
    selected = selected_groups(rows, config["groups"], rng)
    with TemporaryDirectory(dir=folder) as location:
        products = supplier_products(selected, Path(location), parse_file)

    mode = "field_rank_reserve"
    retrieval = search_type(engine.search, mode)
    limit = engine.config["hybrid_limit"]
    positions = semantic.CHOICES[:limit]
    deviations = defaultdict(list)
    leaders = Counter()
    prior = result["position_prior"]
    prior.update(requested=len(selected), measured=0, leaders=leaders,
                 languages=dict(Counter(row["language"] for row in selected)))
    artifact_path = folder / f"position-prior-{number:02}.json"
    for row in selected:
        if not available():
            break
        product = products[row["id"]]
        paths = [leaf for leaf, _ in retrieval.retrieve(product.evidence, limit, product.language)]
        if len(paths) != limit:
            continue
        rng.shuffle(paths)
        prompt = semantic.messages(engine.instructions, NEUTRAL_EVIDENCE[row["language"]], engine.catalog, paths)
        raw, _ = engine.model.choose(prompt, limit)
        center = mean(raw[letter] for letter in positions)
        for letter in positions:
            deviations[letter].append(raw[letter] - center)
        leaders[max(positions, key=raw.get)] += 1
        prior["measured"] += 1
        publish(f"Estimating option positions from training prompts · {prior['measured']}/{len(selected)}")
    if prior["measured"] != len(selected):
        result.update(status="partial", finished_at=now())
        publish("Saved the partial neutral calibration", True)
        return
    offsets = {letter: median(deviations[letter]) for letter in positions}
    center = mean(offsets.values())
    offsets = {letter: value - center for letter, value in offsets.items()}
    prior.update(offsets=offsets, option_count=limit)
    write_json(artifact_path, {"id": f"{spec['session']}-{number:02}-position-prior", "seed": spec["sample_seed"],
                               "training_sha256": inventory["sha256"], "manifest_sha256": fingerprint,
                               "sample_ids": [row["id"] for row in selected], **prior})
    result["prior_artifact"] = {"path": artifact_path.relative_to(ROOT).as_posix(), "sha256": digest(artifact_path)}

    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, panel in spec["panels"].items():
            if not available():
                break
            source, articles = load_panel(panel, spec["trace_seed"], parse_file, engine, manifest, folder)
            scope = {"target": len(source), "paired": 0, "groups": len({row["group"] for row in source}),
                     "families": len({row["expected"].rsplit("/", 1)[0] for row in source if row["expected"]}),
                     "dataset_sha256": panel.get("native_review", panel)["sha256"], "label": panel["label"],
                     "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"],
                     "unresolved": sum(row.get("validation_status") == "unresolved" for row in source)}
            result["panels"][name] = scope
            measurements = {name: [] for name in STRENGTHS}
            for row in source:
                if not available():
                    break
                old = trace[name, row["id"]]
                if (old["expected"], old["group"], old["validation_status"]) != (
                    row["expected"], row["group"], row.get("validation_status")
                ):
                    raise ValueError("Detached score trace does not match the article version")
                outcomes = {policy: apply_policy(old, strength, offsets, engine, runtime, semantic, articles[row["id"]])
                            for policy, strength in STRENGTHS.items()}
                if outcomes["normal"] != old["outcomes"]["normal"]:
                    raise ValueError("The position prior replay changed the unadjusted outcome")
                expected = row["expected"]
                paths = [leaf for leaf, _ in old["ranked"]]
                if not paths and outcomes["normal"]:
                    paths = [outcomes["normal"]]
                if row.get("validation_status") != "unresolved":
                    for policy, leaf in outcomes.items():
                        measurements[policy].append((expected, leaf == expected, "classified" if leaf else "needs_review",
                                                     leaf, paths))
                output.write(json.dumps({"suite": name, "id": row["id"], "expected": expected, "group": row["group"],
                                         "outcomes": outcomes, "validation_status": row.get("validation_status")}) + "\n")
                scope["paired"] += 1
            summary[name] = {method: quality(observations) for method, observations in measurements.items()}
            output.flush()
            publish(f"Replayed the same model scores · {name} {scope['paired']}/{scope['target']}", True)
    complete = len(result["panels"]) == len(spec["panels"]) and all(
        scope["target"] == scope["paired"] for scope in result["panels"].values())
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the independent position prior and matched replay", True)


if __name__ == "__main__":
    main()
