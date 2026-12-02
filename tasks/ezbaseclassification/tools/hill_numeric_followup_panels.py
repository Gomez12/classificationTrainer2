"""Freeze fresh product groups for direct 200-path ranking and review training."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_lancedb_compounds import refined_menus
from hill_lancedb_retrieval import candidate_sets, recall
from hill_model import assert_inputs, bounded_stop
from hill_numeric_data import counters, families
from hill_numeric_transfer_panels import distinct
from lancedb_catalog import CatalogSearch
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, PROGRESS, update_current


def reviewed_supplier_panel(config, catalog):
    manifest = read_json(ROOT / config["supplier_verification"])
    archive = {row["id"]: row for row in rows(manifest["source"])}
    occupied = families(config["previous_events"])
    for desc in config["protected_panels"]:
        occupied.update(families(rows(desc)))
    panel = []
    for native_case in manifest["verified"]:
        row = archive[native_case["id"]]
        if (row["expected"] != native_case["expected"] or row["expected"] not in catalog.nodes
                or row["evidence_sha256"] != native_case["evidence_sha256"]):
            raise ValueError(f"Reviewed truth changed for {row['id']}")
        keys = families([row])
        if keys & occupied:
            raise ValueError(f"The reviewed article {row['id']} overlaps a registered family")
        occupied.update(keys)
        panel.append({**row, "rationale": native_case["rationale"], "label_status": "teacher_verified"})
    if not panel:
        raise ValueError("The supplier supplement has no verified cases")
    return {"verified_supplier_additional_confirmation": panel}, 0, 0


def ambiguity_panels(config, catalog):
    from breadth_ingestion import expected_cues, write_fixture
    from runtime.supplier_input import iter_file_products

    occupied = families(config["previous_events"])
    for desc in config["protected_panels"]:
        occupied.update(families(rows(desc)))
    sys.path.append(str(ROOT / "tasks/product-classification/tools"))
    result = {}
    for name in ("ambiguous_synthetic_development", "ambiguous_synthetic_confirmation"):
        source = []
        for row in normalized_rows(config["ambiguous_sources"][name]):
            alternatives = row.get("possible_leaves", [])
            if row["expected"] or len(set(alternatives)) != 2:
                continue
            if all(path in catalog.nodes and path.rpartition("/")[0] == row["group"] for path in alternatives):
                source.append({**row, "fixture_language": row["language"]})
        selected = distinct(source, occupied, config["limits"][name], config["seed"])
        batches = defaultdict(list)
        for row in selected:
            batches[row["format"], row["language"]].append(row)
        observed = {}
        with TemporaryDirectory(prefix="ezbase-ambiguity-") as temp:
            for index, ((format_name, locale), batch) in enumerate(batches.items()):
                folder = Path(temp) / str(index)
                folder.mkdir()
                fixture = write_fixture(batch, folder, format_name, locale)
                for article in iter_file_products(fixture, fixture.suffix.lower()):
                    if article.reason or article.product_id in observed:
                        raise ValueError(f"Invalid or duplicate parsed ambiguity fixture: {article.product_id}")
                    observed[article.product_id] = article
        if not selected or observed.keys() != {row["id"] for row in selected}:
            raise ValueError(f"The {name} panel has missing ambiguous articles")
        ready = []
        for row in selected:
            article = observed[row["id"]]
            if not expected_cues(catalog, row, article):
                raise ValueError(f"The product source lost a review cue for {row['id']}")
            ready.append({**row, "language": article.language, "evidence": article.evidence})
        result[name] = ready
    return result, 0, 0


def exact_transfer_panels(config, catalog):
    held = set().union(*(families(rows(desc)) for desc in config["protected_panels"]))
    train_history = set(config["numeric_training_families"])
    observed = held | train_history | set(config["inherited_families"])
    leaves = set(catalog.leaves)

    def usable(row):
        return row["evidence"] and (row["expected"] is None or row["expected"] in leaves)

    def sample(source, occupied, size, seed):
        return [*distinct((row for row in source if row["expected"]), occupied, size[0], seed),
                *distinct((row for row in source if not row["expected"]), occupied, size[1], seed)]

    gold = [row for row in rows(config["golden_source"]) if usable(row)]
    panels = {name: sample(gold, observed, config["limits"][name], config["seed"] + offset)
              for offset, name in enumerate(("golden_synthetic_confirmation", "golden_synthetic_exploration"))}
    source_families = families(gold)
    protected = held | train_history | source_families
    for path in config["protected"]:
        manifest = read_json(ROOT / path)
        protected.update(manifest.get("family_ids", manifest.get("reserved_families", ())))

    training = []
    retained = 0
    for name, descriptor in config["training_sources"].items():
        pool = []
        for row in normalized_rows(descriptor):
            if name == "german" and row.get("language") != "de":
                continue
            if usable(row) and not families([row]) & protected:
                pool.append(row)
        selected = sample(pool, protected, config["limits"][name], config["seed"] + len(training))
        training.extend(selected)
        if name == "retained":
            retained = len(selected)
    panels["training"] = training
    occupied = set()
    for name, panel in panels.items():
        keys = families(panel)
        if not panel or keys & occupied:
            raise ValueError(f"The exact-transfer {name} panel is empty or overlaps another split")
        occupied.update(keys)
    return panels, retained, len(training) - retained


def collect(config, catalog):
    if "supplier_verification" in config:
        return reviewed_supplier_panel(config, catalog)
    if "ambiguous_sources" in config:
        return ambiguity_panels(config, catalog)
    if "golden_source" in config:
        return exact_transfer_panels(config, catalog)
    prior = {key: rows(value) for key, value in config["previous_panels"].items()}
    visited = set().union(*(families(panel) for panel in prior.values()))
    for desc in config["previous_scores"]:
        visited.update(families(rows(desc)))
    visited.update(families(config["previous_events"]))
    protected = set(visited)
    for path in config["protected"]:
        manifest = read_json(ROOT / path)
        protected.update(manifest.get("family_ids", manifest.get("reserved_families", ())))

    panels = {}
    for name in ("verified_supplier_confirmation", "golden_synthetic_confirmation"):
        source = rows(config["fresh_sources"][name])
        protected.update(families(source))
        clean = [row for row in source if row["evidence"] and
                 (not row["expected"] or row["expected"] in catalog.nodes)]
        panels[name] = distinct(clean, visited, config["limits"][name], config["seed"])

    observed = families([row for desc in config["previous_scores"] for row in rows(desc)])
    inherited = families(config["previous_events"])
    unavailable = set(visited)
    for name in ("verified_supplier_development", "golden_synthetic_exploration"):
        invalid = inherited | observed | families(prior["training"])
        invalid.update(set().union(*(families(panel) for panel in panels.values())))
        # Use the established development archive for exploration, keeping the new confirmation separate.
        clean = [row for row in prior[name] if not families([row]) & invalid]
        panels[name] = distinct(clean, invalid, config["limits"][name], config["seed"])
        unavailable.update(families(panels[name]))

    numeric_training = families(config["previous_numeric_events"])
    usable = [row for row in prior["training"] if not families([row]) & (numeric_training | observed)]
    used = unavailable - families(prior["training"])
    retained = distinct(usable, used, config["limits"]["retained_training"], config["seed"])
    protected.update(used | families(retained))
    archive = (row for row in normalized_rows(config["additional_training"])
               if row["evidence"] and (not row["expected"] or row["expected"] in catalog.nodes))
    added = distinct(archive, protected, config["limits"]["extra_training"], config["seed"])
    panels["training"] = retained + added
    occupied = set()
    for name, panel in panels.items():
        keys = families(panel)
        if not panel:
            raise ValueError(f"The {name} panel has no eligible independent groups")
        if keys & occupied:
            raise ValueError(f"The {name} panel overlaps another split")
        occupied.update(keys)
    return panels, len(retained), len(added)


def complete_menu(menus, policy, siblings, leaves, seed):
    primary = menus[policy]
    if len(primary) >= 200:
        return primary
    available = dict.fromkeys(primary)
    for mode in ("hybrid_200", "word_and_compound_200", "legacy_200", "lancedb_200"):
        available.update(dict.fromkeys(menus.get(mode, ())))
    for path in list(available)[:20]:
        if len(available) >= 200:
            break
        available.update(dict.fromkeys(siblings[path.rpartition("/")[0]]))
    if len(available) < 200:
        fallback = [path for path in leaves if path not in available]
        available.update(dict.fromkeys(Random(seed).sample(fallback, 200 - len(available))))
    return list(available)[:200]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=50)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The selected classification model differs from the session reference")
    catalog = classifier.catalog
    valid = set(catalog.leaves)
    siblings = defaultdict(list)
    for path in catalog.leaves:
        siblings[path.rpartition("/")[0]].append(path)
    panels, retained, added = collect(config, catalog)

    def open_index(key):
        snapshot = config[key]
        return CatalogSearch(ROOT / snapshot["path"], catalog.version, snapshot["snapshot_sha256"])

    word, compound = open_index("word_index"), open_index("compound_index")
    result = {}
    count = 0
    padded = Counter()
    for name, panel in panels.items():
        ready = []
        for row in panel:
            if monotonic() >= stop:
                raise TimeoutError(f"The session could not freeze all cases for {name}")
            menu = row.get("menus")
            if menu is None:
                menu = refined_menus(compound, {**row, "menus": candidate_sets(classifier, word, row)})
            policy = config["policy"]
            original_width = len(menu[policy])
            paths = complete_menu(menu, policy, siblings, catalog.leaves, f"{config['seed']}|{row['id']}")
            if len(paths) != 200 or len(set(paths)) != 200 or set(paths) - valid:
                raise ValueError(f"Missing 200 different valid choices for article {row['id']}")
            if original_width < 200:
                menu = {**menu, policy: paths}
                padded[name] += 1
            ready.append({**row, "cohort": name, "menus": menu, "initial_retrieval_width": original_width})
            count += 1
            if count % 40 == 0:
                update_current(phase=f"Prepared {count} cases with 200 catalog paths", device="cpu",
                               hill_metrics={"frozen cases": count})
        ambiguous = [row for row in ready if len(row.get("possible_leaves", [])) >= 2 and not row["expected"]]
        both = sum(set(row["possible_leaves"]) <= set(row["menus"][config["policy"]]) for row in ambiguous)
        result[name] = {"trace": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", ready),
                        "profile": counters(ready), "recall": recall(ready),
                        "ambiguity": {"labeled_controls": len(ambiguous), "both_routes_offered": both}}
    seconds = monotonic() - started
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"catalog": catalog.version, "splits": result, "retained_training_groups": retained,
                         "additional_training_groups": added, "short_candidate_lists": padded, "seconds": seconds})
    update_current(phase=f"Froze {count} separated direct ranking and review cases", device="cpu",
                   hill_metrics={"frozen cases": count, "cases per minute": 60 * count / seconds},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
