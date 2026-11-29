"""Check the active preview JSON serializer on every catalog path and locale."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


def verify(classifier, stop):
    catalog = classifier.catalog
    counts = Counter()
    for leaf in catalog.leaves:
        if monotonic() >= stop:
            raise TimeoutError("The complete active preview catalog contract exceeded its bound")
        product_id = f"catalog-contract-{leaf.replace('/', '-')}"
        product = Product("structured-contract", leaf, product_id, None, "", "und")
        ids = leaf.split("/")
        for language in catalog.languages:
            detail = catalog.result(leaf, language)
            result = classifier.finish(product, "classified", detail=detail, requested=language)
            entry = result["Classification"][0]
            entry["Confidence"] = 0.5
            classifier.validator.validate(result)
            localized = [detail[f"Classification{level}Description"] for level in range(1, 5)]
            hierarchy = [detail[f"Classification{level}Id"] for level in range(1, 5)]
            if (detail["DescriptionLanguage"] != language or hierarchy != ids
                    or localized != catalog.labels(leaf, language) or result["ProductId"] != product_id
                    or json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False)) != result):
                raise ValueError("The active serializer changed the hierarchy, language, or article identity")
            counts[language] += 1
    for language in catalog.languages:
        product = Product("structured-contract", language, "review-control", None, "", "und")
        reviewed = classifier.finish(product, "needs_review", "ambiguous_product", requested=language)
        if reviewed["Classification"][0]["Confidence"] is not None:
            raise ValueError("The review serialization has unexpected confidence")
    if classifier.model is not None:
        raise ValueError("The structured catalog validation must use no model forwards")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=18)
    reference = load_reference("cpu")
    if reference[-1].identifier != config["profile_id"]:
        raise ValueError("The active preview profile differs from the declared contract")
    classifier = ReferenceClassifier(*reference, "cpu")
    counts = verify(classifier, stop)
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"catalog": classifier.catalog.version, "profile": reference[-1].identifier,
                         "exact_path_contracts": counts, "distinct_paths": len(classifier.catalog.leaves),
                         "review_controls": len(counts), "new_model_forwards": 0,
                         "confidence": "Fixed numeric and null serialization controls",
                         "seconds": monotonic() - started})
    update_current(phase="Verified active CLI JSON schemas across every current catalog path in four locales",
                   hill_metrics={"structured catalog results": sum(counts.values())}, device="cpu",
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
