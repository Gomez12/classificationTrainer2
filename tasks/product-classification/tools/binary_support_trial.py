"""Compare base and adapted per-candidate evidence scores on frozen article panels."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from adapter_trials import load_adapter
from archive_trial import reader
from binary_options import BinaryOptions
from breadth_trial import load_panel
from entailment_data_trial import hard_candidate
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def match_question(product, catalog, candidates):
    options = [
        {"option": letter, "dutch": catalog.labels(candidate, "nl-NL")[1:],
         "english": catalog.labels(candidate, "en")[2:]}
        for letter, candidate in zip("AB", candidates)
    ]
    return [{"content": json.dumps({"product": product.evidence, "options": options}, ensure_ascii=False)}]


def summarize(articles):
    result = Counter()
    for comparisons in articles:
        if len(comparisons) == 2:
            exact, other = comparisons
            result["two_candidate_articles"] += 1
            result["exact_preferred"] += exact[1] > other[1]
        if not any(supported for supported, _ in comparisons):
            result["articles_without_supported_candidate"] += 1
            result["all_unsupported_rejected"] += all(score < 0 for _, score in comparisons)
        for supported, value in comparisons:
            result["candidate_pairs"] += 1
            result["supported_pairs" if supported else "unsupported_pairs"] += 1
            result["correct_supported" if supported else "correct_unsupported"] += (value >= 0) == supported
    if result["supported_pairs"] and result["unsupported_pairs"]:
        result["balanced_accuracy"] = (
            result["correct_supported"] / result["supported_pairs"]
            + result["correct_unsupported"] / result["unsupported_pairs"]
        ) / 2
    return dict(result)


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
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=25)
    result = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
        "metrics": {}, "support_panels": {}, "comparison_mode": "binary_support_fixed_candidates",
    }
    points = defaultdict(lambda: defaultdict(list))
    timings = defaultdict(list)
    last_checkpoint = 0

    def publish(phase, force=False):
        nonlocal last_checkpoint
        if not force and monotonic() - last_checkpoint < 10:
            return
        last_checkpoint = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss,
                      support_scores={name: {arm: summarize(rows) for arm, rows in sides.items()}
                                      for name, sides in points.items()},
                      metrics={arm: {"median_article_model_seconds": median(rows)} for arm, rows in timings.items() if rows})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying the binary candidate scorer and the exact checkpoint", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    package = "binary_support_runtime"
    file_reader = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    base = classifier.model
    base.model = load_adapter(ROOT, base.model, spec["adapter"])
    evaluator = BinaryOptions(base, 0)
    catalog = classifier.catalog
    leaves = set(catalog.leaves)
    result.update(device=base.device, learned_adapter=spec["adapter"],
                  standalone_bundle={"release_id": manifest["release_id"], "manifest_sha256": digest(bundle / "manifest.json"),
                                     "path": bundle.relative_to(ROOT).as_posix()})
    complete = True

    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, descriptor in spec["panels"].items():
            rows, products = load_panel(descriptor, spec["sample_seed"], file_reader, classifier, manifest, folder)
            resolved = [row for row in rows if row.get("validation_status") != "unresolved"]
            counts = Counter()
            families = {row["expected"].rsplit("/", 1)[0] for row in resolved if row["expected"]}
            result["support_panels"][panel] = {
                "case_count": len(rows), "available_cases": len(resolved), "observed_articles": 0,
                "groups": len({row["group"] for row in resolved}), "families": len(families),
                "dataset_sha256": (descriptor["native_review"]["sha256"] if descriptor.get("native_review")
                                   else descriptor["sha256"]), "label": descriptor["label"],
            }
            for row in resolved:
                if monotonic() >= args.deadline - 25 or datetime.now(timezone.utc) >= wall:
                    complete = False
                    break
                product = products[row["id"]]
                exact = row["expected"]
                other, contrast = hard_candidate(classifier.search, catalog, product, exact, leaves)
                choices = [candidate for candidate in (exact, other) if candidate]
                if not choices:
                    counts["no_candidates"] += 1
                    continue
                if any(candidate not in leaves for candidate in choices):
                    raise ValueError("Every tested candidate must be a pinned catalog leaf")
                counts[contrast or "exact_only"] += 1
                question = match_question(product, catalog, choices)
                with base.model.disable_adapter():
                    first, first_time = evaluator.choose(question, len(choices))
                second, second_time = evaluator.choose(question, len(choices))
                for arm, values, seconds in (("reference", first, first_time), ("challenger", second, second_time)):
                    scores = [(candidate == exact, values[letter]) for letter, candidate in zip("AB", choices)]
                    if not all(isfinite(value) for _, value in scores):
                        raise ValueError("Candidate support scores must be finite")
                    points[panel][arm].append(scores)
                    timings[arm].append(seconds)
                    output.write(json.dumps({"panel": panel, "case": row["id"], "group": row["group"], "arm": arm,
                                             "candidate_paths": choices, "supported_and_score": scores,
                                             "contrast": contrast, "model_seconds": seconds}, ensure_ascii=False) + "\n")
                result["support_panels"][panel]["observed_articles"] += 1
                result["support_panels"][panel]["candidate_types"] = dict(counts)
                observed = result["support_panels"][panel]["observed_articles"]
                publish(f"Paired base and adapted binary support scores · {panel} · {observed}/{len(resolved)}")
            output.flush()
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the matched candidate scores for Teacher review", True)


if __name__ == "__main__":
    main()
