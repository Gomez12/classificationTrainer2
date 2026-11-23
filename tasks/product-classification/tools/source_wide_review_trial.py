"""Retry semantic reviews with four new catalog options while preserving base decisions."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from breadth_trial import load_panel
from catalog_family_retrieval import CatalogFamilyRetrieval
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from source_retrieval_ceiling_trial import append_distinct
from title_trial import predicted, quality


def extra_choices(product, original, sealed, roles, families):
    wide = [leaf for leaf, _ in sealed.retrieve_product(product, 72)]
    role = [leaf for leaf, _ in roles.rank(product.evidence, product.language)]
    _, nominated_families, nominations = families.views(product)
    nominees = [leaf for parent, _ in nominated_families for leaf, _ in nominations.get(parent, ())]
    return append_distinct(original, (nominees, wide, role, wide))[len(original):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    settings = spec["wide_review"]
    number_before = settings["reference_round"]
    prior = progress["rounds"][number_before - 1]
    path = (ROOT / prior["diagnostics"]["path"]).resolve()
    earlier = TASK / "experiments/configs" / f"{identifier(spec['session'])}-{number_before:02}.json"
    if (prior["status"] != "measured" or not prior.get("teacher_review") or not path.is_relative_to(folder)
            or digest(path) != prior["diagnostics"]["sha256"] or digest(earlier) != settings["reference_config_sha256"]):
        raise ValueError("The reviewed original model results differ from the sealed reference")
    original_config = read_json(earlier)
    if (not original_config.get("compare_reviewed_natural_curriculum")
            or any(original_config[key] != spec[key] for key in ("panels", "models", "sample_seed", "catalog_version"))):
        raise ValueError("The wide comparison requires identical reviewed evaluation panels")
    previous = {(row["suite"], row["id"]): row for row in read_jsonl(path) if row["method"] == "reference"}
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != prior["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The compared releases must share the model, catalog, and instruction set")
    package = "source_wide_review_runtime"
    parse = reader(bundle, package)
    module = import_module(f"{package}.classifier")
    engine = module.Classifier(bundle, args.model_dir)
    engine.warm()
    adapter = original_config["checkpoints"]["synthetic_recipe"]
    engine.model.model = load_adapter(ROOT, engine.model.model, adapter)
    engine.adapter = verified_adapter_directory(ROOT, adapter)
    if engine.model.device != prior["device"] or engine.config["hybrid_limit"] != 8 or not engine.article_series_review:
        raise ValueError("The source checkpoint used a different inference policy")
    lexical = module.MachineFunctionSearch(engine.catalog, engine.search)
    role = RoleExpansionSearch(engine.catalog, engine.search, ROLE_REPLACEMENT_MODE)
    reference_search = role.attach(module.MachineFunctionSearch(engine.catalog, engine.search))
    family_index = CatalogFamilyRetrieval(engine.catalog, engine.search, "catalog_family_reserve")
    expanded = module.MachineFunctionSearch(engine.catalog, engine.search)
    engine.series_search = expanded
    width = settings.get("retry_width", 12)
    if width not in {8, 12}:
        raise ValueError("Compare at the original or expanded verified option width")
    engine.config["hybrid_limit"] = width

    counts = defaultdict(Counter)
    metrics = defaultdict(lambda: defaultdict(list))
    durations = []
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "device": engine.model.device, "release_eligible": False}

    def publish(phase):
        scores = {name: {arm: quality(rows) for arm, rows in arms.items()} for name, arms in metrics.items()}
        result.update(phase=phase, updated_at=now(),
                      metrics={arm: {"synthetic": scores.get("golden_synthetic", {}).get(arm, {}),
                                     "native": scores.get("dirtyinput", {}).get(arm, {})}
                               for arm in ("reference", "challenger")},
                      wide_review={"counts": counts, "scores": scores,
                                   "median_retry_seconds": median(durations) if durations else None},
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss *
                      (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progress, result)

    publish("Loaded the pinned model and original article decisions")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            segment = "dirtyinput" if "native_review" in panel else "golden_synthetic"
            for row in rows:
                if monotonic() >= args.deadline - 16:
                    result["status"] = "partial"
                    publish("Saved matched review retries within the experiment interval")
                    return
                base = previous.pop((suite, row["id"]))
                if (base["expected"], base["group"]) != (row["expected"], row["group"]):
                    raise ValueError("The frozen original decisions have different labels or groups")
                expected = row["expected"]
                base_status, base_leaf, options = (base[key] for key in ("status", "prediction", "candidates"))
                status, leaf, offered = base_status, base_leaf, options
                counts[segment]["paired"] += 1
                additions = []
                policy = "preserved"
                retry_margin = retry_choice = None
                if base_status == "needs_review" and len(options) == 8 and base["model_seconds"] is not None:
                    product = products[row["id"]]
                    ranked = reference_search.retrieve_product(product, 8)
                    if [candidate for candidate, _ in ranked] != options:
                        raise ValueError("The eight saved candidate choices differ from fresh retrieval")
                    started = monotonic()
                    additions = extra_choices(product, options, lexical, role.roles, family_index)
                    if additions:
                        retained = min(len(options), width - len(additions))
                        offered = [*options[:retained], *additions]
                        expanded.retrieve_product = lambda _product, _limit: [
                            *ranked[:retained], *((candidate, ranked[-1][1]) for candidate in additions)]
                        with engine.model.model.disable_adapter():
                            output_record, info = engine.classify(product)
                        retry_status, retry_leaf = predicted(output_record)
                        if ((output_record["ProductId"], output_record["Source"]["Locator"]) !=
                                (product.product_id, product.location)
                                or info["candidates"] != offered or retry_status not in {"classified", "needs_review"}):
                            raise ValueError("A new semantic decision differs from its planned option set or input contract")
                        retry_margin, retry_choice = info.get("margin"), retry_leaf
                        policy = "no_new_supported_choice"
                        if retry_status == "classified" and retry_leaf in additions:
                            status, leaf = retry_status, retry_leaf
                            policy = "issued_new_option"
                        durations.append(monotonic() - started)
                        counts[segment]["retried"] += 1
                        counts[segment]["added_expected"] += expected in additions
                counts[segment][policy] += 1
                if row.get("validation_status") == "unresolved":
                    counts[segment]["issued_unresolved"] += bool(leaf and not base_leaf)
                else:
                    metrics[segment]["reference"].append((expected, base_leaf == expected, base_status, base_leaf, options))
                    metrics[segment]["challenger"].append((expected, leaf == expected, status, leaf, offered))
                record = {"suite": suite, "id": row["id"], "group": row["group"], "expected": expected,
                          "validation_status": row.get("validation_status"), "base_status": base_status,
                          "base_prediction": base_leaf, "status": status, "prediction": leaf, "policy": policy,
                          "added_choices": additions, "unfiltered_prediction": retry_choice, "margin": retry_margin}
                output.write(json.dumps(record) + "\n")
                if monotonic() - checkpoint > 15:
                    checkpoint = monotonic()
                    output.flush()
                    publish(f"Compared {sum(item['paired'] for item in counts.values())} matched articles")
    if previous:
        raise ValueError("The paired evaluation omitted original articles")
    result.update(status="measured", finished_at=now())
    publish("Saved the matched impact of wider review-only semantic choices")


if __name__ == "__main__":
    main()
