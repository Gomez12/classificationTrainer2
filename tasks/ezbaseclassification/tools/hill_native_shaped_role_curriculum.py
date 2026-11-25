"""Build guarded, supplier-shaped role variants and ordinary training replay."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, folding, make_exact, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, diversity_order
from hill_reference_training import NOTES
from teacher import CATALOG, FOLDER, RELEASE, SOURCE_TASK, update_current


COMPATIBLE_REFERENCE = {
    "nl-NL": "Geschikt voor de uitvoering bij de compatibiliteitsreferentie: {}",
    "en": "Compatible version listed for reference: {}",
    "fr": "Version compatible indiquée à titre de référence : {}",
    "de": "Kompatible Ausführung als Referenz: {}",
}


def contrast_options(catalog, blocked):
    families = defaultdict(list)
    captions = {}
    for leaf in catalog.leaves:
        if leaf not in blocked:
            families[leaf.rpartition("/")[0]].append(leaf)
            captions[leaf] = {folding(text) for text in catalog.nodes[leaf].values()}
    return families, captions


def build_roles(catalog, source, blocked, config):
    families, captions = contrast_options(catalog, blocked)
    variants = {}
    for row in source:
        if not (leaf := row["expected"]) or row.get("training_variant") == "native caption corroborated":
            continue
        if row["fixture_language"] not in COMPATIBLE_REFERENCE:
            continue
        siblings = [item for item in families[row["group"]] if item != leaf and captions[item].isdisjoint(captions[leaf])]
        if siblings:
            variants[row["id"]] = min(siblings, key=lambda item: order(config["seed"], f"{row['id']}|{item}"))
    candidates = [row for row in source if row["id"] in variants]
    chosen = diversity_order(candidates, config["role_target"], config["seed"])
    if len(chosen) != config["role_target"]:
        raise ValueError("The selected category scope cannot support the requested role curriculum")
    fixtures = []
    for index, row in enumerate(chosen):
        leaf, language = row["expected"], row["fixture_language"]
        alternative = variants[row["id"]]
        other = catalog.nodes[alternative][language]
        role = index % 4
        shape = make_exact(catalog, leaf, language, 4 if role == 3 else 0, index, None)
        _, _, _, _, unit, _, _, _, excluded = WORDS[language]
        if role == 0:
            shape["input"]["attributes"]["Compatibility"] = COMPATIBLE_REFERENCE[language].format(other)
            variant = "compatible counterpart field"
        elif role == 1:
            shape["input"]["description"] = f"{NOTES[language][0].format(other)}. {unit}."
            variant = "counterpart ordered separately"
        elif role == 2:
            shape["input"]["description"] = f"{unit}. {excluded}: {other}."
            variant = "later excluded counterpart"
        else:
            shape["input"]["description"] = f"{excluded}: {other}. {unit}."
            variant = "supplied item and excluded counterpart"
        shape.update(
            id=f"native-shaped-role-train-{index + 1:05}",
            source=row.get("source", "retained supplier shape"), format=row["format"],
            layout="supplier-shaped product roles", scope_evidence=variant, parent_id=row["id"],
            required_distractors=[alternative],
        )
        fixtures.append(shape)
    return fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / config["guard"])
    blocked_families = set(guard["family_ids"])
    blocked_leaves = set(guard["blocked_leaves"])
    prior = verify_checkpoint(config["checkpoint"])
    used = {row["id"] for row in read_json(prior / "training.json")["events"]}
    source = list(normalized_rows(config["training"]))
    for row in source:
        labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
        if row["group"] in blocked_families or blocked_leaves.intersection(labels):
            raise ValueError("The training bank contains protected evidence")
        if any(leaf.rpartition("/")[0] != row["group"] for leaf in labels):
            raise ValueError("The training bank has a mismatched label and category family")
    fixtures = build_roles(catalog, source, blocked_leaves, config)
    rejected = Counter()
    roles = []
    with TemporaryDirectory(dir=FOLDER, prefix="native-shaped-role-") as temporary:
        for case, row in parse_batch(fixtures, catalog, iter_file_products, Path(temporary), rejected):
            alternative = case["required_distractors"][0]
            label = folding(catalog.nodes[alternative][row["fixture_language"]])
            if f" {label} " not in f" {folding(row['evidence'])} ":
                raise ValueError("An explicit comparison item was lost during parsing")
            roles.append({**row, "parent_id": case["parent_id"], "required_distractors": [alternative],
                          "training_variant": row["scope_evidence"]})
    if len(roles) != len(fixtures) or rejected:
        raise ValueError(f"The role evidence did not round-trip: {dict(rejected)}")
    unused = [row for row in source if row["id"] not in used]
    controls = diversity_order((row for row in unused if not row["expected"]), config["review_target"], config["seed"] + 1)
    replay = diversity_order((row for row in unused if row["expected"]), config["replay_target"], config["seed"] + 2)
    if len(controls) != config["review_target"] or len(replay) != config["replay_target"]:
        raise ValueError("The bank cannot supply the validated unused ordinary and review rows")
    records = roles + replay + controls
    if len({row["id"] for row in records}) != len(records) or used.intersection(row["id"] for row in records):
        raise ValueError("The selected curriculum repeats an earlier training identity")
    prefix = FOLDER / config["id"]
    output = prefix.with_suffix(".json")
    report = {
        "dataset": persist(prefix.with_name(prefix.name + "-training.jsonl.gz"), records),
        "fixtures": persist(prefix.with_name(prefix.name + "-fixtures.jsonl.gz"), fixtures),
        "scanned": len(source), "records": len(records), "role_variants": len(roles),
        "ordinary_variants": len(replay), "review_controls": len(controls),
        "families": len({row["group"] for row in records}),
        "role_families": len({row["group"] for row in roles}),
        "variant_counts": Counter(row["training_variant"] for row in roles),
        "formats": Counter(row["format"] for row in records),
        "languages": Counter(row["fixture_language"] for row in records),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Built {len(roles)} safeguarded supplier-shaped product-role training examples",
                   breadth_datasets={"role examples": len(roles), "ordinary cases": len(replay),
                                     "review controls": len(controls), "role families": report["role_families"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
