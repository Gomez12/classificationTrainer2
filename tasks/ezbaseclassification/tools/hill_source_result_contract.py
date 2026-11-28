"""Validate official JSON for recorded native classifier outcomes and source identities."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def locator(case):
    location = case.get("source_location") or case.get("location")
    if isinstance(location, dict):
        if "page" not in location or "line" not in location:
            raise ValueError("Incomplete PDF source address")
        return f"page:{location['page']}:line:{location['line']}"
    if not isinstance(location, str) or not location:
        raise ValueError("The native article is missing its source address")
    return location


def checked_cohort(descriptor):
    cases = {row["id"]: row for row in normalized_rows(descriptor["panel"])}
    seen = set()
    for score in source_rows(descriptor["trace"]):
        key = score["id"]
        case = cases[key]
        if key in seen or any(score[field] != case[field] for field in ("id", "group", "expected", "language", "format")):
            raise ValueError("A recorded decision belongs to different frozen evidence")
        if score["menu"] != case[descriptor["menu_field"]]:
            raise ValueError("A recorded decision uses different catalog options")
        if score["prediction"] and score["prediction"] not in score["menu"]:
            raise ValueError("A recorded decision issued a path outside the frozen options")
        seen.add(key)
        yield case, score
    if seen != cases.keys():
        raise ValueError("The source JSON audit requires every frozen decision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from jsonschema import Draft202012Validator
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product

    catalog = Catalog(ROOT / config["current_catalog"])
    schema = read_json(ROOT / config["schema"])
    Draft202012Validator.check_schema(schema)
    serializer = SimpleNamespace(manifest={"release_id": config["id"]}, catalog=catalog,
                                 reference={"id": config["model_identifier"]}, method="semantic-hybrid",
                                 validator=Draft202012Validator(schema))
    leaves = set(catalog.leaves)
    by_cohort = {}
    output = FOLDER / f"{config['id']}-official-results.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for name, descriptor in config["cohorts"].items():
            count = Counter()
            for case, score in checked_cohort(descriptor):
                identity = case.get("product_id")
                if not identity:
                    raise ValueError("A reviewed native case needs its original article ID")
                source = (descriptor.get("source_files", {}).get(case["source"])
                          or case.get("file") or case["source"])
                address = locator(case)
                product = Product(source, address, identity, case.get("supplier_id"),
                                  case["evidence"], case["language"])
                leaf = score["prediction"]
                if leaf and leaf not in leaves:
                    raise ValueError("The recorded outcome references a retired or invalid catalog class")
                for requested in config["request_locales"]:
                    language = catalog.language(requested, leaf) if leaf else None
                    status = "classified" if language else "needs_review"
                    reason = None if language else ("description_language_unavailable" if leaf else
                             "no_supported_candidate" if score["answer"] == "X" else "ambiguous_product")
                    result = Classifier.finish(serializer, product, status, reason,
                                               catalog.result(leaf, language) if language else None, requested=requested)
                    if (result["ProductId"] != identity or result["Source"] != {"File": source, "Locator": address}
                            or result["InputLanguage"] != case["language"]):
                        raise ValueError("A serialized result changed its native product identity")
                    entry, = result["Classification"]
                    detail = entry["EzBaseClassification"]
                    if detail:
                        path = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5))
                        labels = [detail[f"Classification{level}Description"] for level in range(1, 5)]
                        if path != leaf or labels != catalog.labels(leaf, language):
                            raise ValueError("An issued JSON result does not reproduce its official catalog hierarchy")
                    encoded = json.dumps({"cohort": name, "result": result}, ensure_ascii=False, allow_nan=False)
                    stream.write(encoded + "\n")
                    count[f"status {status}"] += 1
                    count[f"requested language {requested}"] += 1
                    count["valid JSON results"] += 1
                count["native articles"] += 1
            by_cohort[name] = count
    report = FOLDER / f"{config['id']}.json"
    validated = sum(count["valid JSON results"] for count in by_cohort.values())
    write_json(report, {"catalog": catalog.version, "cohorts": by_cohort, "valid_JSON_results": validated,
                        "results": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase=f"Validated {validated} native JSON outputs with original article IDs",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
