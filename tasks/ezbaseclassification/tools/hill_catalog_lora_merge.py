"""Compare CPU decisions and timing before and after merging the fitted LoRA."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_catalog_prefix_cpu import standard_decision
from hill_evaluate import paired_measures, verify_checkpoint
from hill_model import assert_inputs, bounded_stop, conversation, load_components
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    checkpoint = verify_checkpoint(config["adapter"])
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    locale_match = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    instruction = PROMPT.read_text()
    policy = config["rank_margins"]
    cases = {row["id"]: row for row in normalized_rows(config["panel"])}
    archived = {row["id"]: row for row in source_rows(config["reference"])}
    if cases.keys() != archived.keys():
        raise ValueError("The timed panel and reference contain different cases")
    prepared = []
    for key, row in cases.items():
        before = archived[key]
        menu = row["menu"]
        locale = row["language"]
        if locale == "und" and locale_match.match(row["evidence"]) == config["typed_choice_locale"]:
            locale = config["typed_choice_locale"]
        if (not menu or locale != before["choice_locale"]
                or any(row[field] != before[field] for field in ("group", "expected", "menu", "language", "format"))):
            raise ValueError("The archived choices or input scope differ")
        messages = conversation({**row, "language": locale}, menu, instruction, product_type, catalog,
                                unknown_choice_locales=config["unknown_choice_locales"])
        prepared.append((row, menu, messages))

    def score(case):
        row, menu, messages = case
        return standard_decision(row, menu, model, messages, policy)

    repeated = {}
    for case in prepared[:config["timed_reference"]]:
        if monotonic() >= stop:
            raise TimeoutError("Could not reproduce the timed CPU reference")
        result = score(case)
        before = archived[result["id"]]
        if (result["prediction"], result["answer"]) != (before["prediction"], before["answer"]):
            raise ValueError("The CPU reference differs from its archive")
        repeated[result["id"]] = result
    merging = monotonic()
    model.model = model.model.merge_and_unload(safe_merge=True).eval()
    merge_seconds = monotonic() - merging
    pairs, timed = [], []
    trace = FOLDER / f"{config['id']}.jsonl"
    with trace.open("x", encoding="utf-8") as stream:
        for case in prepared:
            if monotonic() >= stop:
                break
            after = score(case)
            key = after["id"]
            before = archived[key]
            if key in repeated:
                timed.append((repeated[key]["seconds"], after["seconds"]))
            pairs.append((before, after))
            stream.write(json.dumps({"reference": before, "candidate": after}, ensure_ascii=False) + "\n")
            stream.flush()
    if not pairs or not timed:
        raise TimeoutError("No matched CPU outcomes and timings were recorded")
    first = summarize(row for row, _ in pairs)
    second = summarize(row for _, row in pairs)
    paired = paired_measures(pairs)
    matches = sum((a["prediction"], a["answer"]) == (b["prediction"], b["answer"]) for a, b in pairs)
    receipt = FOLDER / f"{config['id']}.json"
    metrics = {
        "records": len(pairs), "planned": len(prepared), "same_decision_and_best_option": matches,
        "max_logit_delta": max(abs(a["scores"][key] - b["scores"][key])
                               for a, b in pairs for key in a["scores"]),
        "timed_pairs": len(timed), "reference_seconds": sum(a for a, _ in timed),
        "merged_seconds": sum(b for _, b in timed), "median_paired_speedup": median(a / b for a, b in timed),
        "merge_seconds": merge_seconds, "peak_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss,
    }
    descriptor = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    write_json(receipt, {**metrics, "baseline": first, "challenger": second,
                         "paired": paired, "trace": descriptor, "seconds": monotonic() - started})
    update_current(phase=f"Compared {len(pairs)} matched CPU decisions with merged LoRA projections",
                   hill_metrics=metrics, scores={"CPU LoRA merging": {"baseline": first, "challenger": second}},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
