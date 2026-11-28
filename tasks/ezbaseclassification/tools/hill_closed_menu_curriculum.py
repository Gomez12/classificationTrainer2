"""Build eight-choice cases that separate a known product from an absent valid option."""

import argparse
from collections import Counter
from itertools import chain, islice
from pathlib import Path
from random import Random
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, diversity_order
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def pair_cases(row, menu, catalog, rng, position):
    target, foil = row["accepted"], row["rejected"]
    locale = row["fixture_language"]
    caption = literal(catalog.labels(target, locale)[-1])
    if target == foil or not caption or row["expected"] != target:
        raise ValueError("An eight-choice contrast needs a distinct verified exact path and foil")
    options = list(islice((item for item in menu if item not in (target, foil)
                           and literal(catalog.labels(item, locale)[-1]) != caption), 7))
    if len(options) < 7:
        raise ValueError(f"A retrieved menu cannot supply seven distinct alternatives for {row['id']}")
    choices = [foil, *options[:6]]
    rng.shuffle(choices)
    offered = list(choices)
    offered.insert(position, target)
    omitted = list(choices)
    omitted.insert(position, options[6])
    return (
        {**row, "id": row["id"] + "-exact-offered", "kind": "exact", "menu": offered,
         "scope_evidence": "verified exact choice offered", "contrast_scope": row["scope_evidence"],
         "rationale": "The frozen input supports the supplied article and includes its exact offered path."},
        {**row, "id": row["id"] + "-exact-omitted", "kind": "review", "menu": omitted, "expected": None,
         "possible_leaves": [target], "scope_evidence": "verified exact choice absent",
         "contrast_scope": row["scope_evidence"],
         "rationale": "The independent article evidence supports a known type whose catalog path is absent from this menu."},
    )


def make_replay(config, known_ids, used_families, fitted, valid, choices):
    pool = (row for row in normalized_rows(config["rehearsal"])
            if row["id"] not in known_ids and row["group"] in fitted - used_families
            and row["expected"] in valid and row["expected"].rpartition("/")[0] == row["group"])
    selected = diversity_order(pool, config["rehearsal_families"], config["seed"] + 7)
    if len(selected) != config["rehearsal_families"]:
        raise ValueError("The regular training bank supplied too few eligible independent rehearsal families")
    rows = []
    for index, row in enumerate(selected):
        target = row["expected"]
        menu = list(islice((path for path in choices(row) if path != target), 7))
        menu.insert(index % 8, target)
        if len(menu) != 8 or len(set(menu)) != 8:
            raise ValueError("The ordinary rehearsal case has an invalid menu")
        rows.append({**row, "id": "closed-menu-rehearsal-" + row["id"], "menu": menu,
                     "scope_evidence": "ordinary exact rehearsal"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def options(row, allowed=None):
        source = menu_views(weighted, row, terms, evidence_terms)
        menu = candidate_menus(row, source, lexical, roles, product_fields)["fused_twelve"]
        seen = set()

        def available(paths):
            for path in paths:
                if path not in seen and (allowed is None or path.rpartition("/")[0] in allowed):
                    seen.add(path)
                    yield path

        yield from available(chain(menu, source["sale_field_weights"], source["first_four_preserved"]))
        wider = lexical.retrieve(row["evidence"], 96, row["language"])
        yield from available(path for path, _ in wider)
        branch, section, _ = row["group"].split("/")
        yield from available(path for path in catalog.leaves if path.startswith(f"{branch}/{section}/"))
        yield from available(path for path in catalog.leaves if path.startswith(f"{branch}/"))

    checkpoint = verify_checkpoint(config["adapter"])
    events = read_json(checkpoint / "training.json")["events"]
    fitted = {event["group"] for event in events}
    known_ids = {event["id"] for event in events}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    if protected & fitted:
        raise ValueError("The fixed adapter contains protected families")
    used = set()
    report = {}
    for ordinal, (split, descriptor) in enumerate(config["splits"].items()):
        training = split == "training"
        if training != descriptor["training_eligible"]:
            raise ValueError("The path contrast manifest identifies a different split role")
        rows, groups = [], set()
        positions, shape_counts = Counter(), Counter()
        rng = Random(config["seed"] + ordinal)
        source = list(normalized_rows(descriptor["panel"]))
        for row in source:
            scope = {row["group"], row["contrast_group"]}
            if scope & (used | groups) or scope - (fitted if training else protected):
                raise ValueError("The eight-choice contrast crosses independent product families")
            groups.update(scope)
            field = row["fixture_language"], row["scope_evidence"]
            selection = shape_counts[field] % 2
            shape_counts[field] += 1
            stratum = field, selection if training else None
            pair = pair_cases(row, options(row, fitted if training else None), catalog, rng, positions[stratum] % 8)
            positions[stratum] += 1
            if training:
                example = pair[selection]
                if example["contrast_group"] == example["group"]:
                    del example["contrast_group"]
                rows.append(example)
            else:
                rows.extend(pair)
        if training:
            replay = make_replay(config, known_ids, groups, fitted, leaves, lambda row: options(row, fitted))
            groups.update(row["group"] for row in replay)
            rows.extend(replay)
            rng.shuffle(rows)
        else:
            verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        used.update(groups)
        if any(len(row["menu"]) != 8 or len(set(row["menu"])) != 8 or set(row["menu"]) - leaves for row in rows):
            raise ValueError("Every training and evaluation menu needs eight valid unique current paths")
        panel = persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", rows)
        report[split] = {"panel": panel, "groups": len(groups), "training_eligible": training,
                         "target_families": len({row["group"] for row in rows}),
                         "languages": Counter(row["fixture_language"] for row in rows),
                         "formats": Counter(row["format"] for row in rows),
                         "kinds": Counter(row["scope_evidence"] for row in rows)}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"catalog": catalog.version, "panels": report, "seconds": monotonic() - started})
    update_current(phase="Froze independent eight-option examples with supported or absent product paths",
                   hill_metrics={name: item["panel"]["records"] for name, item in report.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
