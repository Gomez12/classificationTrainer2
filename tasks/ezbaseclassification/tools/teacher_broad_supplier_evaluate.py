"""Evaluate supplier continuation checkpoints on matched development or frozen menus."""

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_shortlist_adapter_eval import Catalog, SemanticModel, choices, metrics


def frozen_cases(config, catalog):
    if os.environ.get("PYTHONHASHSEED") != str(config["hash_seed"]):
        raise ValueError("The confirmation seed must be pinned")
    known = read_json(ROOT / config["training_curriculum"])
    trained_families = {row["family"] for row in known}
    trained_families.update(path.rsplit("/", 1)[0] for row in known for path in row["menu"])
    search = ProductSearch(catalog)
    output = []
    with (ROOT / config["panel"]).open(encoding="utf-8", newline="") as stream:
        for case in csv.DictReader(stream, delimiter="\t"):
            expected = case["expected"]
            if expected and (expected not in catalog.leaves or expected.rsplit("/", 1)[0] in trained_families):
                raise ValueError(f"Protected path leaked into the training curriculum: {expected}")
            query = f"{case['title']} | {case['evidence']}"
            menu = [path for path, _ in search.retrieve(query, 8, case["language"])]
            output.append({**case, "menu": menu, "panel": "frozen confirmation"})
    return output


def development_cases(config):
    current = read_json(ROOT / config["retrieval"])
    reference = read_json(ROOT / config["cached_reference"])
    expected = read_json(ROOT / config["reference_config"])
    for key in ("device", "instructions", "catalog"):
        if config[key] != expected[key]:
            raise ValueError(f"The cached reference differs on {key}")
    if reference["model"] != config["models"][0]["id"]:
        raise ValueError("The cached reference uses a different base model")
    checkpoint = next(item for item in reference["checkpoints"] if item["steps"] == 128)
    if checkpoint != config["reference"]:
        raise ValueError("The cached reference uses a different adapter")
    output = []
    for row, archived in zip(current["results"], reference["results"], strict=True):
        cached = archived["outcomes"]["step_128"]
        menu = row["outcomes"]["joint"]["paths"]
        if archived["id"] != row["id"] or archived["expected"] != row["expected"] or menu != cached["menu"]:
            raise ValueError("The cached reference uses different cases or candidates")
        output.append({**row, "menu": menu, "cached": cached})
    return output


def paired(rows, arm):
    counts = Counter(correct_gains=0, correct_regressions=0, wrong_added=0, wrong_removed=0,
                     appropriate_review_gains=0, appropriate_review_regressions=0)
    for row in rows:
        expected = row["expected"]
        baseline = row["outcomes"]["reference"]["path"]
        candidate = row["outcomes"][arm]["path"]
        if expected:
            counts.update(correct_gains=(baseline != expected and candidate == expected),
                          correct_regressions=(baseline == expected and candidate != expected),
                          wrong_added=(baseline in (None, expected) and candidate not in (None, expected)),
                          wrong_removed=(candidate in (None, expected) and baseline not in (None, expected)))
        else:
            counts.update(appropriate_review_gains=(baseline is not None and candidate is None),
                          appropriate_review_regressions=(baseline is None and candidate is not None))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    from peft import PeftModel

    begun = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    output = ROOT / config["output"]
    if config["mode"] == "confirmation":
        rows = frozen_cases(config, catalog)
    else:
        rows = development_cases(config)
    menus = output.with_name(output.stem + "-menus.json")
    write_json(menus, [{key: row[key] for key in ("id", "expected", "menu")} for row in rows])

    model_ref = config["models"][0]
    model = SemanticModel(ROOT / model_ref["download_path"], model_ref, device=config["device"])
    checkpoints = {f"step_{row['steps']}": row for row in config["challengers"]}
    if config["mode"] == "confirmation":
        checkpoints = {"reference": config["reference"], **checkpoints}
    for index, (key, checkpoint) in enumerate(checkpoints.items()):
        for filename, checksum in checkpoint["files"].items():
            if digest(ROOT / checkpoint["path"] / filename) != checksum:
                raise ValueError(f"Adapter file changed: {filename}")
        if index == 0:
            model.model = PeftModel.from_pretrained(model.model, ROOT / checkpoint["path"], adapter_name=key)
        else:
            model.model.load_adapter(ROOT / checkpoint["path"], adapter_name=key)
    model.model.eval()
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    for row in rows:
        existing = row.pop("cached", None)
        row["outcomes"] = {"reference": existing} if existing is not None else {}
        for name in checkpoints:
            model.model.set_adapter(name)
            row["outcomes"][name] = choices(model, row, row["menu"], instructions, catalog)

    names = ("reference", *(name for name in checkpoints if name != "reference"))
    scopes = {"overall": rows}
    for scope in sorted({row["panel"] for row in rows}):
        scopes[scope] = [row for row in rows if row["panel"] == scope]
    elapsed = perf_counter() - begun
    write_json(output, {"catalog": catalog.version, "model": model_ref["id"], "checkpoints": checkpoints,
                        "mode": config["mode"], "paired_cases": len(rows), "results": rows,
                        "measurements": {panel: {name: metrics(cases, name) for name in names}
                                         for panel, cases in scopes.items()},
                        "paired_deltas": {name: paired(rows, name) for name in names if name != "reference"},
                        "frozen_menus": {"path": menus.relative_to(ROOT).as_posix(), "sha256": digest(menus)},
                        "elapsed_seconds": elapsed, "paired_cases_per_minute": 60 * len(rows) / elapsed,
                        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
