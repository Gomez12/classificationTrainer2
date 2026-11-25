"""Check narrowly scoped fallbacks on the shared recorded supplier comparison."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def load_results(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("A frozen recorded width comparison changed")
    with path.open(encoding="utf-8") as source:
        rows = list(map(json.loads, source))
    by_id = {row["base"]["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Repeated evaluation identity in the score archive")
    return by_id


def strategy(base, untrained, fitted):
    unchanged = base["prediction"]
    first, second = untrained["prediction"], fitted["prediction"]
    shared = first if first and first == second else None
    appended = shared if shared not in base["menu"] else None
    return {"reference": unchanged, "fitted_width": second,
            "review_then_fitted": unchanged or second,
            "review_then_agreement": unchanged or shared,
            "review_then_new_agreement": unchanged or appended}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    original = load_results(config["original"])
    trained = load_results(config["adapted"])
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product

    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    serializer = Classifier(RELEASE, method="semantic-hybrid")
    serializer.catalog = catalog
    serializer.manifest = {**serializer.manifest, "release_id": config["id"]}
    by_strategy = defaultdict(list)
    examples = defaultdict(list)
    traffic = Counter()
    jointly_scored = 0
    for identity, newer in trained.items():
        if identity not in original:
            continue
        older = original[identity]
        base = newer["base"]
        untrained, fitted = older["fitted"], newer["fitted"]
        fields = ("id", "group", "expected", "format", "language")
        if (any(k not in base for k in fields)
                or any(tuple(row[k] for k in fields) != tuple(base[k] for k in fields)
                       for row in (older["base"], untrained, fitted))
                or base["prediction"] != older["base"]["prediction"] or fitted["menu"] != untrained["menu"]):
            raise ValueError("Stored results do not represent the same supplier product or selection options")
        jointly_scored += 1
        for label, path in strategy(base, untrained, fitted).items():
            menu = list(dict.fromkeys(base["menu"] + fitted["menu"]))
            product = Product("supplier-evaluation", identity, identity, None, "", base["language"])
            if path:
                if path not in leaves or path not in menu:
                    raise ValueError("A fallback prediction does not exist in the verified catalog choice set")
                output = serializer.finish(product, "classified", detail=catalog.result(path, "nl-NL"))
                actual = output["Classification"][0]["EzBaseClassification"]
                if "/".join(actual[f"Classification{i}Id"] for i in range(1, 5)) != path:
                    raise ValueError("The supplier output did not preserve the complete catalog path")
            else:
                serializer.finish(product, "needs_review", reason="insufficient_classification_evidence")
            traffic[label] += 1
            row = {**base, "menu": menu if label != "reference" else base["menu"], "prediction": path}
            by_strategy[label].append(row)
            if path != base["prediction"] and len(examples[label]) < 20:
                expected = base["expected"]
                examples[label].append({"id": identity, "expected": expected, "predicted": path,
                                        "outside narrow menu": path not in base["menu"], "exact": path == expected,
                                        "expected_caption": catalog.nodes[expected]["nl-NL"] if expected else None,
                                        "predicted_caption": catalog.nodes[path]["nl-NL"] if path else None})
    if jointly_scored != config["records"]:
        raise ValueError("The common supplier panel differs from the declared size")
    reference = by_strategy["reference"]
    result = {}
    for name, rows in by_strategy.items():
        ids = {row["prediction"] for row in rows if row["prediction"] and row["prediction"] == row["expected"]}
        frozen_ids = {row["prediction"] for row in reference if row["prediction"] and row["prediction"] == row["expected"]}
        result[name] = {"metrics": summarize(rows), "distinct_exact": len(ids), "new_leaves": sorted(ids - frozen_ids),
                        "lost_leaves": sorted(frozen_ids - ids), "paired": paired_measures(zip(reference, rows)),
                        "valid_outputs": traffic[name]}
    path = FOLDER / f"{config['id']}.json"
    report = {"paired": jointly_scored, "strategies": result, "examples": examples, "seconds": monotonic() - started,
              "scope": "Retrospective shared supplier diagnostic. A frozen prospective confirmation is required."}
    write_json(path, report)
    update_current(phase=f"Validated {sum(traffic.values()):,} stored comparison and fallback outcomes",
                   hill_metrics={name: item["distinct_exact"] for name, item in result.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
