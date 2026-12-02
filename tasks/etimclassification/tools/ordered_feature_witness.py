"""Replay an evidence gate on frozen feature development predictions."""

import argparse
from collections import Counter
from time import monotonic

from runtime.feature_witness import value_supported
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    source = ARTIFACTS / cfg["predictions"]["path"]
    if checksum(source) != cfg["predictions"]["sha256"]:
        raise ValueError("The fixed model development outcomes changed")
    original = read_json(source)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    reports = {}
    for spec in cfg["panels"]:
        started = monotonic()
        name = spec["name"]
        cases = checked_rows(spec)
        rows = {r["id"]: r for r in cases}
        panel = original["panels"][name]
        basis = panel["arms"][cfg["baseline"]]
        by_feature = {(r["case_id"], r["feature_id"]): r for r in basis["known_class_details"]}
        arms = {}
        for arm in cfg["trained"]:
            evidence = panel["arms"][arm]
            known, actual, extra = Counter(), Counter(), Counter()
            changes = []
            for detail in evidence["known_class_details"]:
                code = detail["feature_id"]
                r = rows[detail["case_id"]]
                current = by_feature[(r["id"], code)]
                candidate, previous = detail["emitted"], current["emitted"]
                catalog = catalogs[r["version"]]
                cls = catalog["Class"][r["class_id"]]
                accepted = (previous is None and candidate is not None
                            and value_supported(catalog, cls, code, r["locale"], r["evidence"], candidate))
                out = candidate if accepted else previous
                known.update(values=1, baseline_matched=previous == detail["expected"],
                             final_matched=out == detail["expected"], baseline_emitted=previous is not None,
                             final_emitted=out is not None, machine_added=accepted)
                if accepted:
                    changes.append({"version": r["version"], "class_id": r["class_id"], "id": r["id"],
                                    "feature_id": code, "value": candidate, "correct": out == detail["expected"]})
            for row, old, new in zip(cases, basis["outcomes"], evidence["outcomes"], strict=True):
                if old["class_id"] != row["class_id"]:
                    continue
                catalog = catalogs[row["version"]]
                cls = catalog["Class"][old["class_id"]]
                selected = {item["feature_id"]: item["value"] for item in old["features"]}
                result = dict(selected)
                for item in new["features"]:
                    code, value = item["feature_id"], item["value"]
                    if code not in result and value_supported(catalog, cls, code, row["locale"], row["evidence"], value):
                        result[code] = value
                        if code not in row["features_expected"]:
                            extra.update(accepted_outside_review=1)
                for code, real in row["features_expected"].items():
                    actual.update(baseline_matched=selected.get(code) == real, final_matched=result.get(code) == real,
                                  covered=1)
            arms[arm] = {"known_class": known, "predicted_class": actual, "extra": extra, "changes": changes}
            print(name, arm, known, actual, extra, flush=True)
        reports[name] = {"cases": len(cases), "paired_cases_per_minute": len(cases)*60/(monotonic()-started),
                         "arms": arms}
    save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": reports})


if __name__ == "__main__":
    main()
