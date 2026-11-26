"""Check CPU memory reduction on matching catalog decisions."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_model_sweep import verify_catalog_diagnostic
from hill_evaluate import paired_measures, verify_checkpoint
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def quantize(model):
    torch = model.torch
    if "qnnpack" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("The local CPU build does not provide QNNPACK")
    torch.backends.quantized.engine = "qnnpack"
    base = model.model.merge_and_unload().eval()
    quantized = {name for name, module in base.named_modules()
                 if name.startswith("model.layers.") and type(module) is torch.nn.Linear}
    if not quantized:
        raise RuntimeError("No decoder projections are eligible for dynamic quantization")
    backend = torch.ao.quantization
    model.model = backend.quantize_dynamic(base, {name: backend.default_dynamic_qconfig for name in quantized},
                                           dtype=torch.qint8, inplace=True)
    return len(quantized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    cases = list(normalized_rows(config["panel"]))
    checkpoint = verify_checkpoint(config["adapter"])
    verify_catalog_diagnostic(cases, checkpoint, False)
    reference = {}
    for descriptor in config["traces"]:
        path = ROOT / descriptor["path"]
        if digest(path) != descriptor["sha256"]:
            raise ValueError("The archived model scores changed")
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row["id"] in reference:
                    raise ValueError("A reference fixture is repeated")
                reference[row["id"]] = row
    sys.path[:0] = [str(TASK/"deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT/config["current_catalog"])
    locale_match = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    instruction = PROMPT.read_text()
    choice_locale = config["typed_choice_locale"]
    aliases = config["unknown_choice_locales"]
    recipe = config["rank_margins"]
    def score(row):
        menu = row["menu"]
        locale = row["language"]
        if locale == "und" and locale_match.match(row["evidence"]) == choice_locale:
            locale = choice_locale
        assert locale == reference[row["id"]]["choice_locale"]
        tokens = model.encode(conversation({**row,"language":locale}, menu, instruction, product_type,
                                           catalog, unknown_choice_locales=aliases))
        logits, elapsed = model_scores(model, [tokens], [menu])
        return choose(top_result(row, menu, logits[0], 0, elapsed), recipe)
    for case in cases:
        original = reference[case["id"]]
        if not case["menu"] or any(original[k] != case[k] for k in ("id","group","menu","expected","language","format")):
            raise ValueError("A cached outcome refers to different product evidence")
    sample_reference = {}
    for row in cases[:config["timed_reference_cases"]]:
        repeated = score(row)
        if repeated["prediction"] != reference[row["id"]]["prediction"]:
            raise ValueError("The current reference did not reproduce its archived decision")
        sample_reference[row["id"]] = repeated["seconds"]
    convert_started = monotonic()
    modules = quantize(model)
    conversion_seconds = monotonic()-convert_started
    update_current(phase=f"Compared original and quantized decoder projections on up to {len(cases)} recorded paths",
                   hill_metrics={"quantized projections":modules,"conversion seconds":round(conversion_seconds,2)},device="cpu")
    pairs = []
    trace = FOLDER / f"{config['id']}.jsonl"
    with trace.open("x",encoding="utf-8") as handle:
        for case in cases:
            if monotonic() >= stop:
                break
            before = reference[case["id"]]
            after = score(case)
            pairs.append((before,after))
            handle.write(json.dumps({"reference":before,"candidate":after},ensure_ascii=False)+"\n")
            handle.flush()
    if not pairs:
        raise TimeoutError("No paired quantized decisions were scored")
    measured = [(sample_reference[row["id"]],row["seconds"]) for _,row in pairs if row["id"] in sample_reference]
    before = summarize(row for row,_ in pairs)
    after = summarize(row for _,row in pairs)
    report = {"baseline":before,"challenger":after,"paired":paired_measures(pairs),"records":len(pairs),
              "planned":len(cases),"quantized_projections":modules,"conversion_seconds":conversion_seconds,
              "same_decision":sum(a["prediction"]==b["prediction"] for a,b in pairs),
              "timed_pairs":len(measured),"timed_reference_seconds":sum(a for a,_ in measured),
              "timed_quantized_seconds":sum(b for _,b in measured),
              "peak_rss_bytes":getrusage(RUSAGE_SELF).ru_maxrss,"seconds":monotonic()-started,
              "trace":{"path":trace.relative_to(ROOT).as_posix(),"sha256":digest(trace)}}
    result = FOLDER / f"{config['id']}.json"
    write_json(result,report)
    update_current(phase=f"Compared {len(pairs)} matched low-memory catalog decisions",
                   hill_metrics={key:report[key] for key in ("records","same_decision","timed_pairs","timed_reference_seconds","timed_quantized_seconds")},
                   scores={"CPU dynamic quantization":{"baseline":before,"challenger":after}},device="cpu")


if __name__ == "__main__":
    main()
