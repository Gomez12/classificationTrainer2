"""Confirm a development-selected adapter on the separately frozen Golden Synthetic split."""

import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_shortlist_adapter_eval import Catalog, SemanticModel, choices, metrics
from runtime.retrieval import ProductSearch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if os.environ.get("PYTHONHASHSEED") != str(config["hash_seed"]):
        raise ValueError("Set the configured hash seed before retrieving confirmation menus")
    from peft import PeftModel

    started = perf_counter()
    reference = config["models"][0]
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    training = read_json(ROOT / config["training_curriculum"])
    training_families = {row["family"] for row in training}
    development = read_json(ROOT / config["development_panel"])
    development_families = {row["expected"].rsplit("/", 1)[0]
                            for row in development["results"] if row["expected"]}
    frozen_rows = []
    with (ROOT / config["confirmation_panel"]).open(encoding="utf-8", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            if row["split"] != "confirmation":
                continue
            expected = row["expected"]
            if expected and (expected not in catalog.leaves
                             or expected.rsplit("/", 1)[0] in training_families | development_families):
                raise ValueError(f"Confirmation path overlaps training or development: {expected}")
            evidence = f"{row['title']} | {row['evidence']}"
            menu = [path for path, _ in search.retrieve(evidence, 8, row["language"])]
            frozen_rows.append({**row, "id": f"confirmation-{index}", "menu": menu})
    if len({row["expected"].rsplit("/", 1)[0] for row in frozen_rows if row["expected"]}) != 20:
        raise ValueError("The confirmation requires all twenty exact families")
    output = ROOT / config["output"]
    frozen_menus = output.with_name(output.stem + "-menus.json")
    write_json(frozen_menus, frozen_rows)

    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    checkpoint = config["checkpoint"]
    for filename, checksum in checkpoint["files"].items():
        if digest(ROOT / checkpoint["path"] / filename) != checksum:
            raise ValueError(f"Adapter file changed: {filename}")
    model.model = PeftModel.from_pretrained(model.model, ROOT / checkpoint["path"])
    model.model.eval()
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    scoring_start = perf_counter()
    for row in frozen_rows:
        with model.model.disable_adapter():
            baseline = choices(model, row, row["menu"], instructions, catalog)
        candidate = choices(model, row, row["menu"], instructions, catalog)
        row["outcomes"] = {"base": baseline, "adapter": candidate}
    scoring_seconds = perf_counter() - scoring_start
    write_json(output, {
        "catalog": catalog.version, "model": reference["id"], "checkpoint": checkpoint,
        "measurements": {arm: metrics(frozen_rows, arm) for arm in ("base", "adapter")},
        "results": frozen_rows, "paired_cases": len(frozen_rows),
        "frozen_menus": {"path": frozen_menus.relative_to(ROOT).as_posix(), "sha256": digest(frozen_menus)},
        "scoring_seconds": scoring_seconds, "elapsed_seconds": perf_counter() - started,
        "paired_cases_per_minute": len(frozen_rows) * 60 / (perf_counter() - started),
    })


if __name__ == "__main__":
    main()
