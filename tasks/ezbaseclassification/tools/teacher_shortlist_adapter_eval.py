"""Compare eligible LoRA checkpoints against cached base choices on identical menus."""

import argparse
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_shortlist_prompt import ABSTAIN, CHOICES, Catalog, SemanticModel, json_prompt, metrics


def choices(model, row, menu, instructions, catalog):
    if not menu:
        return {"path": None, "choice": ABSTAIN, "menu": menu, "seconds": 0.0}
    prompt = json_prompt(instructions, f"{row['title']} | {row['evidence']}", catalog, menu, row["language"])
    scores, elapsed = model.choose(prompt, len(menu))
    choice = max(scores, key=scores.get)
    return {"path": menu[CHOICES.index(choice)] if choice != ABSTAIN else None,
            "choice": choice, "menu": menu, "seconds": elapsed, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    from peft import PeftModel

    begin = perf_counter()
    receipt = read_json(ROOT / config["fit_receipt"])
    reference = config["models"][0]
    if receipt["model"] != reference["id"]:
        raise ValueError("The LoRA adapters were fit against a different base")
    checkpoints = receipt["checkpoints"]
    for checkpoint in checkpoints:
        for filename, checksum in checkpoint["files"].items():
            if digest(ROOT / checkpoint["path"] / filename) != checksum:
                raise ValueError(f"Adapter file changed: {filename}")
    catalog = Catalog(ROOT / config["catalog"])
    base = read_json(ROOT / config["baseline_model_evaluation"])
    retrieval = read_json(ROOT / config["paired_evaluation"])
    if (base["catalog"], base["model"], base["device"]) != (catalog.version, reference["id"], config["device"]):
        raise ValueError("Cached base choices require the identical catalog, model and device")
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    names = [f"step_{checkpoint['steps']}" for checkpoint in checkpoints]
    for name, checkpoint in zip(names, checkpoints, strict=True):
        if name == names[0]:
            model.model = PeftModel.from_pretrained(model.model, ROOT / checkpoint["path"], adapter_name=name)
        else:
            model.model.load_adapter(ROOT / checkpoint["path"], adapter_name=name)
    model.model.eval()
    load_seconds = perf_counter() - begin
    scoring_start = perf_counter()
    results = []
    for case, archived in zip(retrieval["results"], base["results"], strict=True):
        if case["id"] != archived["id"] or case["expected"] != archived["expected"]:
            raise ValueError("Cached base outcomes do not match the evaluation cases")
        baseline = archived["outcomes"]["json_joint"]
        menu = case["outcomes"]["joint"]["paths"]
        if menu != baseline["menu"]:
            raise ValueError("A candidate menu changed")
        row = {key: archived[key] for key in ("id", "panel", "language", "title", "expected")}
        row["outcomes"] = {"base": baseline}
        for name in names:
            model.model.set_adapter(name)
            row["outcomes"][name] = choices(model, case, menu, instructions, catalog)
        results.append(row)
    scoring_seconds = perf_counter() - scoring_start
    scopes = {"overall": results}
    scopes.update({name: [row for row in results if row["panel"] == name] for name in retrieval["panels"]})
    write_json(ROOT / config["output"], {
        "catalog": catalog.version, "model": reference["id"], "checkpoints": checkpoints,
        "measurements": {name: {arm: metrics(cases, arm) for arm in ("base", *names)}
                         for name, cases in scopes.items()},
        "results": results, "paired_cases": len(results), "cached_base_outcomes": len(results),
        "paired_cases_per_minute": len(results) * 60 / (load_seconds + scoring_seconds),
        "load_seconds": load_seconds, "scoring_seconds": scoring_seconds,
        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    main()
