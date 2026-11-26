"""Compare guarded reuse of the existing model's identical system prefix on CPU."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_model_sweep import verify_catalog_diagnostic
from hill_evaluate import paired_measures, verify_checkpoint
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_prefix_choice import uncertain
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def standard_decision(row, menu, model, messages, policy):
    encoded = model.encode(messages)
    scores, seconds = model_scores(model, [encoded], [menu])
    return choose(top_result(row, menu, scores[0], 0, seconds), policy)


def cached_decision(row, menu, model, messages, policy, cache, buffer):
    scores, seconds = cache.choose(messages, len(menu))
    result = choose(top_result(row, menu, scores, 0, seconds), policy)
    if cache.last["route"] in {"hit", "filled"} and uncertain(result, policy, buffer):
        backstop = standard_decision(row, menu, model, messages, policy)
        return {**backstop, "seconds": backstop["seconds"] + seconds}, True
    return result, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=32)
    checkpoint = verify_checkpoint(config["adapter"])
    cases = list(normalized_rows(config["panel"]))
    verify_catalog_diagnostic(cases, checkpoint, False)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog
    from runtime.prefix_cache_options import PrefixCacheOptions

    catalog = Catalog(ROOT / config["current_catalog"])
    locale_match = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    cache = PrefixCacheOptions(model)
    instruction = PROMPT.read_text()
    policy = config["rank_margins"]
    pairs = []
    differences = []
    fallbacks = 0
    trace = FOLDER / f"{config['id']}.jsonl"
    with trace.open("x", encoding="utf-8") as stream:
        for row in cases:
            if monotonic() >= stop:
                break
            locale = row["language"]
            if locale == "und" and locale_match.match(row["evidence"]) == config["typed_choice_locale"]:
                locale = config["typed_choice_locale"]
            menu = row["menu"]
            messages = conversation({**row, "language":locale}, menu, instruction, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])

            def baseline():
                return standard_decision(row, menu, model, messages, policy)

            def candidate():
                return cached_decision(row, menu, model, messages, policy, cache, config["decision_buffer"])

            if len(pairs) % 2:
                first = baseline()
                second, fallback = candidate()
            else:
                second, fallback = candidate()
                first = baseline()
            fallbacks += fallback
            pairs.append((first,second))
            differences.append(max(abs(first["scores"][key] - second["scores"][key]) for key in second["scores"]))
            stream.write(json.dumps({"reference":first,"candidate":second,"route":cache.last,"fallback":fallback})+"\n")
            stream.flush()
    if not pairs:
        raise TimeoutError("No prefix parity pairs completed")
    before = summarize(a for a,_ in pairs)
    after = summarize(b for _,b in pairs)
    same = sum((a["prediction"],a["answer"]) == (b["prediction"],b["answer"]) for a,b in pairs)
    output = FOLDER / f"{config['id']}.json"
    result = {"baseline":before,"challenger":after,"paired":paired_measures(pairs),"records":len(pairs),
              "same_outcomes_and_best_option":same,"guard_fallbacks":fallbacks,"maximum_logit_difference":max(differences),
              "reference_seconds":sum(a["seconds"] for a,_ in pairs),
              "cached_seconds":sum(b["seconds"] for _,b in pairs),"seconds":monotonic()-started,
              "trace":{"path":trace.relative_to(ROOT).as_posix(),"sha256":digest(trace)}}
    write_json(output,result)
    update_current(phase=f"Measured {len(pairs)} current CPU prefix parity cases",
                   hill_metrics={k:result[k] for k in ("records","same_outcomes_and_best_option","reference_seconds","cached_seconds",
                                                       "guard_fallbacks","maximum_logit_difference")},
                   scores={"Guarded CPU prefix":{"baseline":before,"challenger":after}},device="cpu")


if __name__ == "__main__":
    main()
