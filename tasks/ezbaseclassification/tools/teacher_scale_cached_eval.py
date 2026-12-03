"""Compare new adapters using the exact menus and two orderings of archived scores."""

import argparse
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_context_prior import verify
from teacher_scale_evaluation_stats import assess
from teacher_wide_numeric import Catalog, evaluate


def evaluate_cached(config):
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    if catalog.version != config["catalog_version"] or not config["challengers"]:
        raise ValueError("Expected a catalog-pinned challenger comparison")
    folder = ROOT / config["directory"]
    books, panels, manifests = {}, {}, {}
    for name, input in config["cohorts"].items():
        file = input["scores"]
        if file not in books:
            books[file] = read_json(ROOT / file)
        book = books[file]
        if (book["catalog"], book["width"], book["adapters"]["reference"]) != (
                catalog.version, config["width"], config["reference"]):
            raise ValueError("The archived reference is not from the expected adapter")
        evidence = read_json(ROOT / input["source"])
        for suffix in ("", "-alternate"):
            key = name + suffix
            original = book["panels"][input.get("panel", name)+suffix]["cases"]
            items = []
            for source, snapshot in zip(evidence, original, strict=True):
                if any(source[field] != snapshot[field] for field in ("id", "expected")):
                    raise ValueError("Archived score row identity changed")
                if (source["paths"] != snapshot["paths"] if not suffix else set(source["paths"]) != set(snapshot["paths"])):
                    raise ValueError("Archived menu changed")
                items.append({**source, "paths":snapshot["paths"]})
            destination = folder / f"{key}.json"
            write_json(destination, items)
            panels[key] = destination.relative_to(ROOT).as_posix()
        manifests[name] = {"source":input["source"], "arms":{"reference":{
            "path":input["scores"],"panel":input.get("panel",name),"arm":"reference","adapter":config["reference"],
        }}}
    first, *rest = config["challengers"]
    scorefile = folder/"scores.json"
    score_path = scorefile.relative_to(ROOT).as_posix()
    evaluate({**config,"panels":panels,"reference":first,"challengers":rest,"output":score_path}, catalog)
    books[score_path] = read_json(scorefile)
    for name, item in manifests.items():
        for index, alternative in enumerate(config["challengers"]):
            arm = f"step_{alternative['steps']}"
            item["arms"][arm] = {"path":score_path,"panel":name,"adapter":alternative,"arm":arm if index else "reference"}
    descriptions = {name:assess(config, entry, books) for name,entry in manifests.items()}
    elapsed = perf_counter()-started
    count = sum(row["cases"] for row in descriptions.values())
    write_json(folder/"match-manifest.json", manifests)
    write_json(folder/"results.json", {
        "cohorts":descriptions,"paired_cases":count,"cached_baseline_pairs":count,
        "scores_sha256":digest(scorefile),"seconds":elapsed,"paired_cases_per_minute":count*60/elapsed,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    evaluate_cached(read_json(parser.parse_args().config))


if __name__ == "__main__":
    main()
