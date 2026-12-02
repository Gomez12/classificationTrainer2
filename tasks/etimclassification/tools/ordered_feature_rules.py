"""Compare deterministic field binding against saved feature oracle measurements."""

import argparse
from collections import Counter
from time import monotonic

from runtime.feature_evidence import axis_values, defined_value, product_evidence
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    oracle_path = ARTIFACTS / cfg["oracle"]["path"]
    if checksum(oracle_path) != cfg["oracle"]["sha256"]:
        raise ValueError("The reference feature oracle changed")
    old = read_json(oracle_path)["panels"]
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    results = {}
    for spec in cfg["panels"]:
        start = monotonic()
        name = spec["name"]
        rows = checked_rows(spec)
        oracle = old[name]["released"]
        gaps = {(r["case_id"], r["feature_id"]): r for r in oracle["gaps"]}
        totals, by_type, details = Counter(), {}, []
        for row in rows:
            catalog = catalogs[row["version"]]
            cls = catalog["Class"][row["class_id"]]
            evidence = row["evidence"][:720]
            snippets = list(product_evidence(evidence))
            dimensions = axis_values(snippets)
            expected_values = row["features_expected"]
            unsupported = row["unsupported"] if isinstance(row.get("unsupported"), list) else []
            for code, field in cls["features"].items():
                options = defined_value(catalog, code, field, row["locale"].split("-")[0].lower(),
                                        snippets, dimensions)
                bound = options[0][0] if len(options) == 1 else None
                explicitly_bound = len(options) == 1
                kind = catalog["Feature"][code]["type"]
                stats = Counter()
                if code in expected_values:
                    expected = expected_values[code]
                    gap = gaps.get((row["id"], code))
                    originally_correct = gap is None
                    old_offered = originally_correct or gap["offered"]
                    added = expected in [item[0] for item in options]
                    stats.update(expected=1, original_offered=old_offered, combined_offered=old_offered or added,
                                 original_correct=originally_correct,
                                 direct_correct=bound == expected if explicitly_bound else originally_correct,
                                 direct_wrong=explicitly_bound and bound != expected,
                                 direct_recovered=explicitly_bound and bound == expected and not originally_correct,
                                 direct_regressed=explicitly_bound and bound != expected and originally_correct)
                    if explicitly_bound:
                        details.append({"case_id": row["id"], "feature_id": code, "version": row["version"],
                                        "class_id": row["class_id"], "typed_value": bound,
                                        "expected": expected, "correct": bound == expected})
                elif explicitly_bound:
                    stats["direct_unsupported" if code in unsupported else "direct_outside_review"] += 1
                totals.update(stats)
                by_type.setdefault(kind, Counter()).update(stats)
        elapsed = monotonic() - start
        results[name] = {"totals": totals, "by_type": by_type, "details": details,
                         "paired_cases_per_minute": len(rows)*60/elapsed}
        print(name, totals, dict(by_type), flush=True)
    save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": results})


if __name__ == "__main__":
    main()
