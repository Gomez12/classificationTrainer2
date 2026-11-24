"""Compare deterministic guarded prefix reuse on the exact incumbent prompt."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from time import monotonic

from baseline import PROMPT, summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compact_prompt import sample_units
from hill_evaluate import verify_checkpoint
from hill_model import OPTION_SYMBOLS, assert_inputs, bounded_stop, conversation, load_components, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, update_current


def decision(row, menu, scores, seconds, margins):
    return choose(top_result(row, menu, scores, 0, seconds), margins)


def uncertain(result, margins, buffer):
    threshold = margins["first"] if result["answer"] == "A" else margins["later"]
    gap = result["gap"]
    return gap <= buffer or result["answer"] != "X" and abs(gap - threshold) <= buffer


def measure(pairs):
    return {name: {**summarize(pair[name] for pair in pairs),
                   "total_model_seconds": round(sum(pair[name]["seconds"] for pair in pairs), 3)}
            for name in ("original", "cached")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    started = monotonic()
    stop = bounded_stop(started, config, progress, reserve=32)
    checkpoint = verify_checkpoint(config["adapter"])
    samples = sample_units(config, checkpoint)
    catalog, article, model = load_components(progress, checkpoint.as_posix())
    from runtime.prefix_cache_options import PrefixCacheOptions

    instructions = PROMPT.read_text()
    cache = PrefixCacheOptions(model)
    routes, matching = Counter(), Counter()
    batches = defaultdict(list)
    scores = defaultdict(list)
    count = 0
    last_report = monotonic()
    candidates = [unit for key in samples for unit in samples[key]]
    trace = FOLDER / f"{config['id']}.jsonl"
    margins = config["rank_margin_policy"]
    with trace.open("x", encoding="utf-8") as stream:
        for label, row, menu in candidates:
            if monotonic() >= stop:
                break
            prompt = conversation(row, menu, instructions, article, catalog,
                                  symbols=OPTION_SYMBOLS[:len(menu)])

            def original():
                logits, seconds = model.choose(prompt, len(menu))
                return decision(row, menu, logits, seconds, margins)

            def cached():
                logits, seconds = cache.choose(prompt, len(menu))
                result = decision(row, menu, logits, seconds, margins)
                active = cache.last["route"] in {"hit", "filled"}
                routes[cache.last["route"]] += 1
                if active and uncertain(result, margins, config["decision_buffer"]):
                    routes["guard recomputation"] += 1
                    replay = original()
                    result = {**replay, "seconds": replay["seconds"] + seconds}
                return result

            if count % 2:
                a, b = original(), cached()
            else:
                b, a = cached(), original()
            matching["records"] += 1
            matching["identical leaf or review"] += a["prediction"] == b["prediction"]
            matching["identical top option"] += a["answer"] == b["answer"]
            scores[label].append(max(abs(a["scores"][k] - b["scores"][k]) for k in a["scores"]))
            batches[label].append({"original": a, "cached": b})
            stream.write(json.dumps({"cohort": label, **batches[label][-1], "cache": cache.last}, ensure_ascii=False) + "\n")
            stream.flush()
            count += 1
            if monotonic() - last_report > 20:
                last_report = monotonic()
                update_current(phase=f"Measured prefix reuse on {count} exactly matched model inputs",
                               scores={name: measure(rows) for name, rows in batches.items()},
                               pairs=count, hill_metrics=dict(matching), device=model.device)
    if not count:
        raise TimeoutError("The prefix experiment did not complete any matched model decisions")
    elapsed = monotonic() - started
    metrics = {label: measure(rows) for label, rows in batches.items()}
    report = {"records": count, "planned": len(candidates), "metrics": metrics, "routes": routes,
              "matching": matching, "seconds": elapsed, "pairs_per_minute": 60 * count / elapsed,
              "diffs": {label: {"maximum": max(values), "median": median(values)} for label, values in scores.items()},
              "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, report)
    update_current(phase=f"Measured guarded prefix reuse for {count} product groups", pairs=count, scores=metrics,
                   hill_metrics={**matching, **routes},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)},
                   device=model.device)


if __name__ == "__main__":
    main()
