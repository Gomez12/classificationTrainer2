"""Create a family-broad fit curriculum with distinct supplier product fields."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import WORDS, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_split_evidence_benchmark import physical_rows, supported_templates
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


VARIANT_LABELS = {
    "nl-NL": ("Uitvoering", "Type", "Productspecificatie"),
    "en": ("Version", "Variant", "Product specification"),
    "fr": ("Version", "Variante", "Spécification du produit"),
    "de": ("Ausführung", "Ausführungsvariante", "Produktspezifikation"),
}


def make_fixtures(templates, seed):
    groups = {row["group"] for row in templates}
    selected = diversity_order(templates, len(groups), seed)
    for index, row in enumerate(selected):
        title, detail, language = row["product_type"], row["product_detail"], row["fixture_language"]
        labels = VARIANT_LABELS[language]
        for number, (variant, props, description) in enumerate((
            ("variant field", {labels[0]: detail}, WORDS[language][4]),
            ("supplier specification field", {labels[1]: detail}, ""),
            ("variant in prose", {}, f"{labels[2]}: {detail}. {WORDS[language][4]}."),
        )):
            yield {"id": f"property-curriculum-{index + 1:05}-{number + 1}",
                   "group": row["group"], "expected": row["expected"], "language": language,
                   "input": {"name": title, "description": description, "attributes": props},
                   "kind": "exact", "scope_evidence": variant, "required_cues": [title, detail],
                   "source": row.get("source", f"synthetic {row.get('layout', row['format'])}"),
                   "layout": row.get("layout", "supplier product fields"), "format": row["format"],
                   "rationale": "Together the product title and variant identify the approved catalog caption."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / config["guard"])
    blocked = set(guard["family_ids"])
    blocked_leaves = set(guard["blocked_leaves"])
    path = verify_checkpoint(config["checkpoint"])
    used = {row["id"] for row in read_json(path / "training.json")["events"]}
    parent = list(normalized_rows(config["training"]))
    for row in parent:
        labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
        if row["group"] in blocked or blocked_leaves.intersection(labels):
            raise ValueError("The parent inventory includes held-out evidence")
        if any(leaf.rpartition("/")[0] != row["group"] for leaf in labels):
            raise ValueError("A catalog caption escaped the parent record's family")
    synth_families = {row["group"] for row in parent if row["expected"] and
                      row.get("training_variant") != "native caption corroborated"}
    templates, _, _ = supported_templates(catalog, config["training"], synth_families)
    templates = [row for row in templates if row.get("training_variant") != "native caption corroborated"]
    fixtures = list(make_fixtures(templates, config["seed"]))
    if len(fixtures) < config["minimum_property_cases"]:
        raise ValueError("The admitted vocabulary and family inventory cannot support the requested breadth")
    with TemporaryDirectory(dir=FOLDER, prefix="property-curriculum-") as folder:
        rows = [{**row, "training_variant": row["scope_evidence"]}
                for row in physical_rows(fixtures, catalog, iter_file_products, Path(folder))]
    if monotonic() > stop or len(rows) != len(fixtures):
        raise TimeoutError("Unable to round-trip the complete training curriculum")
    unused = [row for row in parent if row["id"] not in used]
    replay = diversity_order((row for row in unused if row["expected"]), config["replay"], config["seed"] + 1)
    controls = diversity_order((row for row in unused if not row["expected"]), config["review"], config["seed"] + 2)
    if len(replay) != config["replay"] or len(controls) != config["review"]:
        raise ValueError("The source did not supply the fixed replay and review targets")
    combined = rows + replay + controls
    ids = {row["id"] for row in combined}
    if len(combined) != len(ids) or ids & used:
        raise ValueError("The new training curriculum repeated a previously fitted identity")
    prefix = FOLDER / config["id"]
    report = {
        "dataset": persist(prefix.with_name(prefix.name + "-training.jsonl.gz"), combined),
        "fixtures": persist(prefix.with_name(prefix.name + "-fixtures.jsonl.gz"), fixtures),
        "records": len(combined), "parent_records": len(parent), "property_records": len(rows),
        "property_families": len({r["group"] for r in rows}), "families": len({r["group"] for r in combined}),
        "review_controls": len(controls), "ordinary_replay": len(replay),
        "formats": Counter(r["format"] for r in rows), "languages": Counter(r["fixture_language"] for r in rows),
        "variants": Counter(r["training_variant"] for r in rows), "seconds": monotonic() - started,
    }
    output = prefix.with_suffix(".json")
    write_json(output, report)
    update_current(phase=f"Verified {len(rows):,} product property variants across {report['property_families']:,} families",
                   breadth_datasets={"property training cases": len(rows), "replay and review": len(replay) + len(controls)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
