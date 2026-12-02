"""Build bounded compact class decisions with explicit no-fit controls."""

import argparse
from collections import Counter, defaultdict
from random import Random
import re

from runtime.decisions import UNKNOWN, class_prompt, compact
from runtime.infer import choice
from tools.compare_search import original_evidence
from tools.german_curriculum import decision
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checked_rows, checksum, model_inputs, read_json, save_json


def training_menus(row, catalogs, peers, width, rng):
    release, code = row["version"], row["class_id"]
    related = [item for item in row["source_menu"] if item != code]
    neighbours = peers[release][row["catalog_group"]]
    near = rng.sample(neighbours, min(width, len(neighbours)))
    shuffled = related.copy()
    rng.shuffle(shuffled)
    ordered = list(dict.fromkeys([*near, *related[:width], *shuffled]))
    noisy = rng.sample(list(catalogs[release]["Class"]), width)
    for kind, candidates in (("hard", ordered), ("mixed", [*shuffled[:width // 2], *noisy]),
                              ("none", ordered[2:] + ordered[:2])):
        menu = [candidate for candidate in dict.fromkeys(candidates + noisy) if candidate != code]
        menu = menu[:width if kind == "none" else width - 1]
        if kind != "none":
            menu.append(code)
        rng.shuffle(menu)
        yield decision(catalogs, row, row["evidence"], menu)


def vet_listings(rows, catalogs, config, rng):
    model = model_inputs(config)
    cleaned, prompts, body_prompts = [], [], []
    for row in rows:
        blocks = [part.strip() for part in row["evidence"].split("|")
                  if part.strip() and not re.fullmatch(r"pipe(?: character separator)?", part.strip(), re.I)]
        if len(blocks) != 2:
            continue
        title, body = blocks
        body = re.sub(r"^pipe\s*:\s*", "", body, flags=re.I)
        words = set(compact(body).split())
        english = len(words & {"with", "for", "the", "featuring", "which", "used", "made", "designed", "its"})
        if row["locale"] != "en" and english >= 4:
            continue
        row = {**row, "evidence": title + " | " + body}
        catalog = catalogs[row["version"]]
        expected = row["class_id"]
        peers = [code for code in row["source_menu"] if code != expected
                 and catalog["Class"][code]["group"] == row["catalog_group"]]
        alternatives = list(dict.fromkeys([*peers, *row["source_menu"]]))
        menu = [candidate for candidate in alternatives if candidate != expected][:7] + [expected]
        rng.shuffle(menu)
        prompts.append((class_prompt(catalog, row["version"], row["evidence"], menu, row["locale"]), len(menu)))
        cleaned.append((row, menu))
        body_prompts.append((class_prompt(catalog, row["version"], body, menu, row["locale"]), len(menu)))
    full_answers = choice(model, prompts, batch_size=24)
    body_answers = choice(model, body_prompts, batch_size=24) if config.get("vet_body") else None
    verified = []
    for (row, menu), (index, margin) in zip(cleaned, full_answers, strict=True):
        body_index, body_margin = next(body_answers) if body_answers is not None else (index, margin)
        if (index < len(menu) and body_index < len(menu) and menu[index] == menu[body_index] == row["class_id"]
                and margin >= config["vet_margin"] and body_margin >= .15):
            verified.append(row)
    print("Generated listings", len(rows), "after cleanup", len(cleaned), "retained by reference judge",
          len(verified), flush=True)
    return verified


def development_cases(rows, catalogs, width):
    for row in rows:
        evidence = original_evidence(row)
        code = row["class_id"]
        options = row["options"]
        chunks = (len(options) + width - 1) // width
        chunk = options.index(code) % chunks if code in options else 0
        yield decision(catalogs, row, evidence, options[chunk::chunks])
        distractor = (chunk + 1) % chunks
        yield decision(catalogs, row, evidence, options[distractor::chunks])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    peers = {}
    for release, catalog in catalogs.items():
        peers[release] = defaultdict(list)
        for code, entry in catalog["Class"].items():
            peers[release][entry["group"]].append(code)
    authored = checked_rows(config["authored"])
    excluded = {row["class_id"] for row in authored}
    examples = checked_rows(config["source"])
    if {row["class_id"] for row in examples} & excluded:
        raise ValueError("Authored confirmation overlaps the synthetic generator classes")
    examples = vet_listings(examples, catalogs, config, rng)
    training = [example for row in examples for example in training_menus(
        row, catalogs, peers, config["width"], rng
    )]
    retention = [row for row in checked_rows(config["retention"])
                 if row["source"] == "IXF-derived synthetic" and row["kind"] == "class"
                 and row["class_id"] not in excluded]
    retention.sort(key=lambda row: row["group_id"])
    retained = rng.sample(retention, config["retention_cases"])
    for row in retained:
        evidence = original_evidence(row)
        options = row["options"]
        keep = [option for option in options if option != row["class_id"]]
        menu = rng.sample(keep, min(config["width"] - 1, len(keep)))
        if row["answer"] != UNKNOWN:
            menu.append(row["class_id"])
        rng.shuffle(menu)
        training.append(decision(catalogs, row, evidence, menu))
    rng.shuffle(training)
    development = list(development_cases(checked_rows(config["development"]), catalogs, config["width"]))
    if {row["group_id"] for row in training} & {row["group_id"] for row in development}:
        raise ValueError("Training overlaps development product groups")
    train_file = config["id"] + ".jsonl"
    dev_file = config["id"] + "-dev.jsonl"
    write_rows(train_file, training)
    write_rows(dev_file, development)
    result = {}
    for name, filename, rows in (("training", train_file, training), ("development", dev_file, development)):
        result[name] = {"path": filename, "sha256": checksum(ARTIFACTS / filename), "decisions": len(rows),
                        "groups": len({row["group_id"] for row in rows}),
                        "families": len({row["catalog_group"] for row in rows}),
                        "without_target": sum(row["answer"] == UNKNOWN for row in rows),
                        "locales": Counter(row["locale"] for row in rows)}
        print(name, result[name], flush=True)
    save_json(ARTIFACTS / f'{config["id"]}-summary.json', result)


if __name__ == "__main__":
    main()
