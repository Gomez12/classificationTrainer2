"""Compare the archived letter-choice prompt with the established JSON-choice prompt."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_shortlist_model import ABSTAIN, CHOICES, Catalog, SemanticModel, metrics


def json_prompt(instructions, article, catalog, menu, language):
    options = {}
    for letter, path in zip(CHOICES, menu):
        locale = catalog.language(language, path)
        options[letter] = " > ".join(catalog.labels(path, locale)[1:])
    content = json.dumps({"article": article, "choices": options}, ensure_ascii=False)
    content = content.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": instructions}, {"role": "user", "content": content}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    retrieval = read_json(ROOT / config["paired_evaluation"])
    baseline = read_json(ROOT / config["baseline_model_evaluation"])
    reference = config["models"][0]
    catalog = Catalog(ROOT / config["catalog"])
    if catalog.version != retrieval["catalog"] or baseline["catalog"] != retrieval["catalog"]:
        raise ValueError("The frozen menus require their original catalog")
    if baseline["model"] != reference["id"] or baseline["device"] != config["device"]:
        raise ValueError("Cached predictions require the identical model and device")
    if [row["id"] for row in baseline["results"]] != [row["id"] for row in retrieval["results"]]:
        raise ValueError("The baseline and challenger require identical case IDs")
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    begin = perf_counter()
    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    load_seconds = perf_counter() - begin

    results = []
    forwards = 0
    scoring_start = perf_counter()
    for row, archived in zip(retrieval["results"], baseline["results"], strict=True):
        challenger = dict(archived)
        challenger["outcomes"] = {}
        article = f"{row['title']} | {row['evidence']}"
        scores_by_menu = {}
        for arm, old in archived["outcomes"].items():
            if old["menu"] != row["outcomes"][arm]["paths"] or archived["expected"] != row["expected"]:
                raise ValueError(f"Cached prediction inputs changed for {row['id']}")
            menu = tuple(old["menu"])
            if menu not in scores_by_menu:
                message = json_prompt(instructions, article, catalog, menu, row["language"])
                scores_by_menu[menu] = model.choose(message, len(menu))
                forwards += 1
            scores, seconds = scores_by_menu[menu]
            choice = max(scores, key=scores.get)
            path = menu[CHOICES.index(choice)] if choice != ABSTAIN else None
            challenger["outcomes"][f"listed_{arm}"] = old
            challenger["outcomes"][f"json_{arm}"] = {"menu": menu, "path": path, "choice": choice,
                                                     "seconds": seconds, "scores": scores}
        results.append(challenger)
    scoring_seconds = perf_counter() - scoring_start

    measures = {}
    for scope in ("overall", *retrieval["panels"]):
        cases = [row for row in results if scope == "overall" or row["panel"] == scope]
        measures[scope] = {arm: metrics(cases, arm) for arm in results[0]["outcomes"]}
    write_json(ROOT / config["output"], {
        "catalog": catalog.version, "model": reference["id"], "device": model.device,
        "measurements": measures, "results": results, "paired_cases": len(results),
        "model_forwards": forwards, "archived_arm_scores_reused": 2 * len(results),
        "scoring_seconds": scoring_seconds, "load_seconds": load_seconds,
        "paired_cases_per_minute": len(results) * 60 / (load_seconds + scoring_seconds),
        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated() if model.device == "cuda" else None,
    })


if __name__ == "__main__":
    main()
