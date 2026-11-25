"""Verify output contracts across all current catalog leaves and retired paths."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

from catalog_coverage import CatalogPaths
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_evidence_audit import canonical_evidence
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    sys.path[:0] = [str(TASK / "deliverables" / "agenttrained" / "runtime"), str(RELEASE)]
    from catalog_evidence import CaptionAgreement
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    serializer = Classifier(RELEASE, method="lexical")
    serializer.manifest = {**serializer.manifest, "release_id": config["id"]}
    current = Catalog(ROOT / config["current_catalog"])
    serializer.catalog = current
    matcher = CaptionAgreement(current, TITLE_FIELDS, DESCRIPTION_FIELDS)
    paths = CatalogPaths(current)
    statistics, languages = Counter(), Counter()
    differences = progress["catalog_refresh"]["comparison"]
    added = set(differences["added_paths"]) & set(current.leaves)
    old_examples, added_examples = [], []
    for leaf in current.leaves:
        if monotonic() >= stop:
            raise TimeoutError("Current catalog contract audit exceeded the active window")
        for locale in current.languages:
            evidence, translations = canonical_evidence(leaf, locale, paths)
            match = matcher.inspect(" | ".join([evidence, *translations]))
            if match.corroborated is not None:
                break
        if match.corroborated != leaf:
            raise ValueError("No catalog language resolves the validated item")
        product_id = f"catalog-contract-{leaf.rsplit('/', 1)[-1]}"
        product = Product("synthetic-contract", leaf, product_id, None, evidence, locale)
        response = serializer.finish(product, "classified", detail=current.result(leaf, "nl-NL"), requested="nl-NL")
        payload = response["Classification"][0]["EzBaseClassification"]
        result_path = "/".join(payload[f"Classification{depth}Id"] for depth in range(1, 5))
        captions = [payload[f"Classification{depth}Description"] for depth in range(1, 5)]
        roundtrip = json.loads(json.dumps(response, ensure_ascii=False))
        if (result_path != leaf or captions != current.labels(leaf, "nl-NL") or roundtrip != response
                or response["ProductId"] != product_id or payload["DescriptionLanguage"] != "nl-NL"):
            raise ValueError("Catalog output round-trip lost identity, labels or path")
        statistics["valid exact outputs"] += 1
        languages[locale] += 1
        if leaf in added:
            added_examples.append({"path": leaf, "captions": captions})
    for retired in differences["removed_paths"]:
        if retired.count("/") != 3:
            continue
        try:
            current.result(retired, "nl-NL")
        except ValueError:
            old_examples.append(retired)
        else:
            raise ValueError("The current snapshot still accepts a retired path")
        product = Product("synthetic-contract", retired, "retired-path-control", None, "", "und")
        serializer.finish(product, "needs_review", reason="retired_catalog_path")
        statistics["valid review outputs"] += 1
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": current.version, "outcomes": statistics, "input_language": languages,
              "verified_new_paths": added_examples, "retired_paths_rejected": old_examples,
              "invalid_paths": 0, "seconds": monotonic() - started, "schema": config["schema"]}
    write_json(output, report)
    update_current(phase=f"Validated Dutch JSON results for {statistics['valid exact outputs']:,} catalog classes",
                   hill_metrics=dict(statistics), provenance={"path": output.relative_to(ROOT).as_posix(),
                                                            "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
