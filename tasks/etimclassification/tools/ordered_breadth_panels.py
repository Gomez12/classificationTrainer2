"""Reserve independent native PDF groups for a blinded product-role review."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from math import isfinite
from random import Random

from runtime.decisions import compact
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def sampled_groups(rows, size, rng):
    rows = list(rows)
    rng.shuffle(rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], row)
    by_title = defaultdict(deque)
    for row in groups.values():
        text = max(row["evidence"].values(), key=len)
        by_title[compact(text.split(" | ", 1)[0])].append(row)
    selected = []
    while by_title and len(selected) < size:
        for title in list(by_title):
            selected.append(by_title[title].popleft())
            if not by_title[title]:
                del by_title[title]
            if len(selected) == size:
                break
    return selected


def normalized(row, version, split):
    locale, evidence = max(row["evidence"].items(), key=lambda pair: len(pair[1]))
    opaque = sha256(f'{row["source_key"]}:{row["product_id"]}'.encode()).hexdigest()[:20]
    return {**row, "id": opaque, "version": version, "locale": locale, "evidence": evidence[:720], "split": split}


def draw(cfg):
    sources = {}
    exercise = []
    rng = Random(cfg["seed"])
    protected = {row["gtin"] for row in checked_rows(cfg["supplier"]) if row.get("gtin")}
    for spec in cfg["sources"]:
        pool = [r for r in checked_rows(spec) if not r.get("gtin") or r["gtin"] not in protected]
        samples = sampled_groups(pool, spec["audit_count"], rng)
        by_group = {r["group_id"] for r in samples}
        ordered = list(cfg["releases"])
        rng.shuffle(ordered)
        cases = [normalized(row, ordered[index % len(ordered)], "confirmation") for index, row in enumerate(samples)]
        exercise.extend(cases)
        train_rows = [row for row in pool if row["group_id"] not in by_group]
        filename = f'{cfg["session"]}-{spec["name"]}-available.jsonl'
        write_rows(filename, train_rows)
        sources[spec["name"]] = {"path": filename, "sha256": checksum(ARTIFACTS / filename),
                                 "available_articles": len(train_rows), "available_groups": len({r["group_id"] for r in train_rows}),
                                 "draw_groups": len(cases), "excluded_gtin_rows": spec.get("total", 0) - len(pool)}
        print(spec["name"], sources[spec["name"]], flush=True)
    filename = f'{cfg["session"]}-breadth-audit-draw.jsonl'
    write_rows(filename, exercise)
    output = {"draw": {"path": filename, "sha256": checksum(ARTIFACTS / filename), "groups": len(exercise)},
              "sources": sources}
    save_json(ARTIFACTS / (cfg["id"] + ".json"), output)


def typed(catalog, cls, code, value):
    if code not in cls["features"]:
        return False
    kind = catalog["Feature"][code]["type"]
    if kind == "Alphanumeric":
        return isinstance(value, str) and value in cls["features"][code]["values"]
    if kind == "Logical":
        return type(value) is bool
    if kind == "Numeric":
        return type(value) in (int, float) and isfinite(value)
    return (kind == "Range" and isinstance(value, list) and len(value) == 2
            and all(type(bound) in (int, float) and isfinite(bound) for bound in value) and value[0] <= value[1])


def audit(cfg):
    rows = checked_rows(cfg["draw"])
    if checksum(cfg["review"]["path"]) != cfg["review"]["sha256"]:
        raise ValueError("Breadth review changed")
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    output = []
    for index, reviewed in read_json(cfg["review"]["path"]).items():
        row = rows[int(index)]
        catalog = catalogs[row["version"]]
        code = reviewed["class_id"]
        cls = catalog["Class"].get(code)
        features = reviewed.get("features", {})
        if cls is None or not reviewed["reason"].strip() or any(
            not typed(catalog, cls, key, value) for key, value in features.items()
        ):
            raise ValueError(f"Review row {index} contains an invalid versioned class or feature")
        output.append({**row, "class_id": code, "catalog_group": cls["group"],
                       "features_expected": features, "review_reason": reviewed["reason"]})
    filename = f'{cfg["session"]}-breadth-reviewed.jsonl'
    write_rows(filename, output)
    result = {"path": filename, "sha256": checksum(ARTIFACTS / filename), "groups": len(output),
              "family_count": len({r["catalog_group"] for r in output}), "class_count": len({r["class_id"] for r in output}),
              "features": sum(len(r["features_expected"]) for r in output),
              "sources": Counter(row["source_key"] for row in output), "releases": Counter(row["version"] for row in output)}
    save_json(ARTIFACTS / (cfg["id"] + ".json"), result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    {"draw": draw, "audit": audit}[cfg["mode"]](cfg)


if __name__ == "__main__":
    main()
