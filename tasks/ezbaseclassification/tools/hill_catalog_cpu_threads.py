"""Compare CPU thread counts on the same frozen catalog choices."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

from baseline import PROMPT
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=22)
    checkpoint = verify_checkpoint(config["adapter"])
    plans = list(normalized_rows(config["plan"]))
    archived = {row["case_index"]: row for row in source_rows(config["reference"])}
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    locales = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    instruction = PROMPT.read_text()
    widths = config["threads"]
    baseline_width = config["cpu_threads"]
    trace = FOLDER / f"{config['id']}.jsonl"
    measurements = defaultdict(list)
    with trace.open("x", encoding="utf-8") as stream:
        for index, position in enumerate(config["positions"]):
            if monotonic() >= stop:
                break
            row, reference = plans[position], archived[position]
            menu = row["menu"]
            locale = row["language"]
            if locale == "und" and locales.match(row["evidence"]) == config["typed_choice_locale"]:
                locale = config["typed_choice_locale"]
            if (not menu or locale != reference["choice_locale"]
                    or any(row[key] != reference[key] for key in ("id", "group", "expected", "menu", "format"))):
                raise ValueError("The archived CPU result differs from the matched case")
            messages = conversation({**row, "language": locale}, menu, instruction, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])
            encoded = model.encode(messages)
            outcomes = {}
            offset = index % len(widths)
            for width in widths[offset:] + widths[:offset]:
                model.torch.set_num_threads(width)
                real_start = monotonic()
                scores, forward = model_scores(model, [encoded], [menu])
                result = choose(top_result(row, menu, scores[0], 0, forward), config["rank_margins"])
                outcomes[width] = {**result, "timed_seconds": monotonic() - real_start}
            baseline = outcomes[baseline_width]
            if (baseline["prediction"], baseline["answer"]) != (reference["prediction"], reference["answer"]):
                raise ValueError("The reference CPU thread count failed to reproduce the archived decision")
            for width, result in outcomes.items():
                measurements[width].append({
                    "exact": result["prediction"] == row["expected"],
                    "same": (baseline["prediction"], baseline["answer"]) == (result["prediction"], result["answer"]),
                    "logit_delta": max(abs(baseline["scores"][key] - value) for key, value in result["scores"].items()),
                    "speedup": baseline["timed_seconds"] / result["timed_seconds"],
                    "timed_seconds": result["timed_seconds"],
                })
            stream.write(json.dumps({"reference": reference, "thread_counts": outcomes}) + "\n")
            stream.flush()
    count = len(measurements[baseline_width])
    if not count:
        raise TimeoutError("No matched thread timings completed")
    metrics = {width: {"exact": sum(row["exact"] for row in rows),
                       "same": sum(row["same"] for row in rows),
                       "maximum_logit_delta": max(row["logit_delta"] for row in rows),
                       "median_paired_speedup": median(row["speedup"] for row in rows),
                       "timed_seconds": sum(row["timed_seconds"] for row in rows)}
               for width, rows in measurements.items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"comparisons": count, "planned": len(config["positions"]), "threads": metrics,
                      "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
                      "seconds": monotonic() - started})
    update_current(phase=f"Compared CPU thread counts on {count} matched cases",
                   hill_metrics={f"median speedup with {width} threads": row["median_paired_speedup"]
                                 for width, row in metrics.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
