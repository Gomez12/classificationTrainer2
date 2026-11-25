"""Evaluate official choice labels inferred from coherent catalog field language."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def load_reference(traces):
    results = {}
    for descriptor in traces:
        source = ROOT / descriptor["path"]
        if descriptor["sha256"] != digest(source):
            raise ValueError("A frozen single-forward language trace changed")
        with source.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row["id"] in results:
                    raise ValueError("Compared score archive contains overlapping catalog evidence")
                results[row["id"]] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    tag = CatalogChoiceLocale(catalog)
    checkpoint = verify_checkpoint(config["adapter"])
    cache = load_reference(config.get("recorded", []))
    exclusions = {row["group"] for known in config.get("exclude", ()) for row in normalized_rows(known)}
    selected = []
    scope = Counter()
    for index, row in enumerate(normalized_rows(config["plan"])):
        if (cache and row["id"] not in cache) or index < config.get("start_at", 0):
            continue
        if row["language"] != "und":
            scope["known language kept"] += 1
            continue
        locale = tag.match(row["evidence"])
        if locale != config["trial_locale"]:
            scope["different or unknown assortment locale"] += 1
            continue
        if row["fixture_language"] != locale:
            raise ValueError("The matched known assortment belongs to the wrong fixture information")
        if row["group"] in exclusions or not row["menu"]:
            continue
        selected.append({**row, "catalog_choice_locale": locale, "case_index": index})
        if not cache:
            exclusions.add(row["group"])
        if len(selected) == config["records"]:
            break
    if not selected:
        raise ValueError("No eligible cases for typed locale comparison")
    verify_panel_exposure({row["id"]: row for row in selected}, checkpoint)
    panel = persist(FOLDER / f"{config['id']}-panel.jsonl.gz", selected)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix())
    instructions = PROMPT.read_text()
    before, after = [], []
    examples = defaultdict(list)
    trace = FOLDER / f"{config['id']}.jsonl"
    last = started

    def prediction(row, language):
        data = {**row, "language": language}
        tokens = model.encode(conversation(data, row["menu"], instructions, product_type, catalog,
                                           unknown_choice_locales=config["unknown_choice_locales"]))
        scores, elapsed = model_scores(model, [tokens], [row["menu"]])
        scored = choose(top_result(row, row["menu"], scores[0], 0, elapsed), config["rank_margins"])
        return {**scored, "case_index": row["case_index"], "choice_locale": language}

    with trace.open("x", encoding="utf-8") as output:
        for row in selected:
            if monotonic() >= stop:
                break
            baseline = cache.get(row["id"])
            if baseline:
                if (baseline["expected"], baseline["menu"], baseline["language"]) != (
                        row["expected"], row["menu"], row["language"]):
                    raise ValueError("The cached language comparison changed the underlying case")
            else:
                baseline = prediction(row, row["language"])
            candidate = prediction(row, row["catalog_choice_locale"])
            before.append(baseline)
            after.append(candidate)
            output.write(json.dumps({"baseline": baseline, "typed_locale": candidate}, ensure_ascii=False) + "\n")
            output.flush()
            if candidate["prediction"] != baseline["prediction"]:
                label = ("exact gained" if candidate["prediction"] == row["expected"] else
                         "exact lost" if baseline["prediction"] == row["expected"] else "other changed")
                if len(examples[label]) < 18:
                    examples[label].append({"id": row["id"], "expected": row["expected"], "before": baseline["prediction"],
                                            "after": candidate["prediction"], "evidence": row["evidence"][:360]})
            if monotonic() - last >= 30:
                last = monotonic()
                update_current(phase=f"Compared catalog-choice language on {len(after):,} held-out cases",
                               hill_metrics={"compared cases": len(after), "exact with typed locale": summarize(after)["correct"]},
                               device=model.device)
    if not before:
        raise TimeoutError("Catalog-choice locale evaluation recorded no cases")
    receipt = FOLDER / f"{config['id']}.json"
    result = {"baseline": summarize(before), "typed_locale": summarize(after),
              "paired": paired_measures(zip(before, after, strict=True)), "cases": len(after), "planned": len(selected),
              "scope": scope, "groups": len({row["group"] for row in after}),
              "panel": panel, "examples": examples, "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
              "seconds": monotonic() - started}
    write_json(receipt, result)
    update_current(phase=f"Measured official {config['trial_locale']} choice display on {len(after):,} matched und cases",
                   hill_metrics={"reference exact": result["baseline"]["correct"], "typed locale exact": result["typed_locale"]["correct"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device=model.device)


if __name__ == "__main__":
    main()
