"""Build disjoint native PDF class groups and add previous verifier retention."""

import argparse
from collections import Counter, defaultdict
from random import Random

from runtime.class_roles import load_native_roles, native_matches
from runtime.class_verification import verify_prompt
from runtime.decisions import MultiViewClassSearch, compact, label
from tools.ordered_breadth_panels import normalized
from tools.prepare_cases import ARTIFACTS, balanced, decision, write_rows
from tools.rank_lexicon import load
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def read_rules(spec, catalogs):
    if checksum(spec["path"]) != spec["sha256"]:
        raise ValueError("Native label rules changed")
    return load_native_roles(spec["path"], catalogs)


def trusted_rows(spec, rules, catalogs, rng):
    reading = checked_rows(spec)
    groups = defaultdict(list)
    releases = sorted(catalogs)
    for row in reading:
        evidence = max(row["evidence"].values(), key=len)
        matched = native_matches(evidence, rules[spec["name"]])
        if len(matched) != 1:
            continue
        code, reason = matched[0]
        possible = [version for version in releases if code in catalogs[version]["Class"]]
        if not possible:
            continue
        version = rng.choice(possible)
        group = catalogs[version]["Class"][code]["group"]
        candidate = normalized(row, version, "train")
        groups[row["group_id"]].append({**candidate, "class_id": code, "catalog_group": group,
                                      "source": f'Native PDF training {spec["name"]}', "label_basis": reason})
    return groups


def decisions(rows, displays, search, families, rng, negatives, *, distinct_local=False):
    for row in rows:
        version = row["version"]
        code = row["class_id"]
        catalog = displays[version]
        menu = search.lookup(version, row["evidence"], limit=48)
        canonical = compact(label(catalog["Class"][code], "en"))
        local = compact(label(catalog["Class"][code], row["locale"]))

        def distinct(candidate):
            entry = catalog["Class"][candidate]
            return (candidate != code and compact(label(entry, "en")) != canonical
                    and (not distinct_local or compact(label(entry, row["locale"])) != local))

        nearby = [k for k in menu if distinct(k)]
        peers = [k for k in families[version, row["catalog_group"]] if distinct(k)]
        rng.shuffle(peers)
        options = list(dict.fromkeys([*nearby[:2], *peers[:4], *nearby[2:18]]))[:negatives]
        if not options:
            continue
        for choice in [code, *options]:
            answer = "fits" if choice == code else "does not fit"
            prompt = verify_prompt(catalog, version, row["evidence"], choice, row["locale"])
            yield decision(row, prompt, answer, ["fits", "does not fit"], "class", answer,
                           proposed_class=choice, parent_group=row["parent_group"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    rng = Random(cfg["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    rules = read_rules(cfg["rules"], catalogs)
    displays, _ = load(cfg["lexicon"], catalogs)
    search = MultiViewClassSearch(displays)
    families = defaultdict(list)
    for version, catalog in catalogs.items():
        for code, cls in catalog["Class"].items():
            families[version, cls["group"]].append(code)
    train_rows, dev_rows = [], []
    protected = {row["group_id"] for row in checked_rows(cfg["protected"])}
    for spec in cfg["sources"]:
        trusted = trusted_rows(spec, rules, catalogs, rng)
        if trusted.keys() & protected:
            raise ValueError("Native training overlaps the frozen breadth draw")
        instances = [rows[0] for rows in trusted.values()]
        development = balanced(instances, spec["development_groups"], 1, cfg["seed"])
        reserved = {r["group_id"] for r in development}
        for case in development:
            dev_rows.append({**case, "parent_group": case["group_id"], "split": "development"})
        for group, candidates in trusted.items():
            if group in reserved:
                continue
            for row in rng.sample(candidates, min(len(candidates), cfg["variants_per_training_group"])):
                train_rows.append({**row, "parent_group": group, "group_id": f'{group}:{row["id"]}'})
    if {r["parent_group"] for r in train_rows} & {r["parent_group"] for r in dev_rows}:
        raise ValueError("Source product variants crossed the development split")
    native_train = list(decisions(train_rows, displays, search, families, rng, cfg["negatives"]))
    native_dev = list(decisions(dev_rows, displays, search, families, rng, cfg["negatives"]))
    old = defaultdict(list)
    for row in checked_rows(cfg["retention"]):
        old[row["group_id"]].append(row)
    retention = [row for group in rng.sample(list(old), min(len(old), cfg["retention_groups"]))
                 for row in old[group]]
    old_dev = checked_rows(cfg["retention_development"])
    output = {"native_training_cases": len(train_rows), "native_group_count": len({r["parent_group"] for r in train_rows}),
              "native_dev_groups": len(dev_rows), "native_classes": len({r["class_id"] for r in train_rows}),
              "native_families": len({r["catalog_group"] for r in train_rows}),
              "native_by_source": Counter(r["source"] for r in train_rows), "panels": {}}
    for split, rows in (("train", native_train + retention), ("development", native_dev + old_dev),
                        ("native-dev-products", dev_rows)):
        rng.shuffle(rows)
        filename = f'{cfg["id"]}-{split}.jsonl'
        write_rows(filename, rows)
        output["panels"][split] = {"path": filename, "sha256": checksum(ARTIFACTS / filename),
                                  "decisions": len(rows), "groups": len({r["group_id"] for r in rows})}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
