"""Expand catalog-derived decisions to 256 options while keeping supplier data held out."""

import argparse
from collections import Counter, defaultdict
from random import Random

from runtime.decisions import CLASS_LIMIT, MAX_CLASS_LIMIT, UNKNOWN
from tools.compare_search import original_evidence
from tools.german_curriculum import decision
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import build_menus, checked_rows, checksum, model_inputs, read_json


def widen(catalogs, peer_groups, row, rng):
    code, release, locale = row["class_id"], row["version"], row["locale"]
    evidence = original_evidence(row)
    menu = row["options"]
    all_codes = catalogs[release]["Class"]
    peers = peer_groups[release, all_codes[code]["group"]]
    similar = rng.sample(peers, min(len(peers), MAX_CLASS_LIMIT - CLASS_LIMIT))
    ranked = list(dict.fromkeys([*menu, *similar]))
    if row["answer"] == UNKNOWN:
        ranked = [option for option in ranked if option != code]
    elif code not in ranked:
        ranked.insert(0, code)
    if len(ranked) < MAX_CLASS_LIMIT:
        taken = set(ranked) | {code}
        tail = [option for option in all_codes if option not in taken]
        ranked.extend(rng.sample(tail, MAX_CLASS_LIMIT - len(ranked)))
    ranked = ranked[:MAX_CLASS_LIMIT]
    if row["answer"] != UNKNOWN and code not in ranked:
        ranked[-1] = code
    if rng.random() < .60:
        rng.shuffle(ranked)
    else:
        front, tail = ranked[:CLASS_LIMIT], ranked[CLASS_LIMIT:]
        rng.shuffle(front)
        rng.shuffle(tail)
        ranked = front + tail
    return decision(catalogs, row, evidence, ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    peer_groups = defaultdict(list)
    for release, tables in catalogs.items():
        for code, entry in tables["Class"].items():
            peer_groups[release, entry["group"]].append(code)
    regular = [row for row in checked_rows(config["source"]) if row["kind"] == "class"]
    german = [row for row in checked_rows(config["german"]) if row["source"] == "IXF German aliases synthetic"]
    selected = rng.sample(regular, config["regular_cases"]) + rng.sample(german, config["german_cases"])
    train = [widen(catalogs, peer_groups, row, rng) for row in selected]
    rng.shuffle(train)
    destination = config["id"] + ".jsonl"
    write_rows(destination, train)
    positions = Counter("unknown" if row["answer"] == UNKNOWN else str((int(row["answer"]) - 1) // CLASS_LIMIT + 1)
                        for row in train)
    print("Training decisions", len(train), "groups", len({row["group_id"] for row in train}),
          "families", len({row["catalog_group"] for row in train}), "locales", dict(Counter(row["locale"] for row in train)),
          "answer quarters", dict(positions), "SHA-256", checksum(ARTIFACTS / destination), flush=True)
    dev = checked_rows(config["development"])
    model = model_inputs(config)
    menus = build_menus(config, catalogs, model, dev, ["wide"])
    if any(menu["wide"][:len(menu["baseline"])] != menu["baseline"] for menu in menus):
        raise ValueError("Wider shortlist lost the original candidates")
    core = ("id", "version", "class_id", "group_id", "catalog_group", "locale", "source")
    wide = [decision(catalogs, {key: row[key] for key in core}, row["evidence"], menu["wide"])
            for row, menu in zip(dev, menus, strict=True)]
    name = config["id"] + "-dev.jsonl"
    write_rows(name, wide)
    print("Development reach", {arm: sum(row["class_id"] in menu[arm]
                                          for row, menu in zip(dev, menus, strict=True))
                                for arm in ("baseline", "wide")}, "out of", len(dev),
          "SHA-256", checksum(ARTIFACTS / name), flush=True)


if __name__ == "__main__":
    main()
