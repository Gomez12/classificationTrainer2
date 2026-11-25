"""Generate the full admitted device-context and variant curriculum before fitting."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_context_variant_benchmark import HOST_FIELDS, MODES, exact_fixture
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_split_evidence_benchmark import physical_rows, supported_templates
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


def fixtures(catalog, rows, templates, blocked, seed):
    aliases = {leaf: {folding(caption) for caption in catalog.nodes[leaf].values()}
               for leaf in catalog.leaves if leaf not in blocked}
    families = defaultdict(list)
    for leaf in aliases:
        families[leaf.rpartition("/")[0]].append(leaf)
    best = {}
    for row in rows:
        leaf = row["expected"]
        locale = row["fixture_language"]
        if not leaf or locale not in HOST_FIELDS or row.get("training_variant") == "native caption corroborated":
            continue
        rank = order(seed, row["id"])
        if leaf not in best or rank < best[leaf][0]:
            best[leaf] = rank, row
    for ordinal, leaf in enumerate(sorted(best), 1):
        _, original = best[leaf]
        row = templates.get(leaf, original)
        locale = row["fixture_language"]
        options = [item for item in families[row["group"]] if item != leaf and locale in catalog.nodes[item]
                   and aliases[leaf].isdisjoint(aliases[item])]
        if not options:
            continue
        alternate = min(options, key=lambda value: order(seed, f"{leaf}|{value}"))
        for number, mode in enumerate(MODES if leaf in templates else MODES[:2], 1):
            yield exact_fixture(catalog, row, alternate, mode, f"context-curriculum-{ordinal:05}-{number}", ordinal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / config["guard"])
    blocked_families, blocked_leaves = set(guard["family_ids"]), set(guard["blocked_leaves"])
    path = verify_checkpoint(config["checkpoint"])
    used = {row["id"] for row in read_json(path / "training.json")["events"]}
    parent = list(normalized_rows(config["training"]))
    for row in parent:
        labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
        if row["group"] in blocked_families or blocked_leaves.intersection(labels):
            raise ValueError("The parent training inventory includes protected families or labels")
        if any(leaf.rpartition("/")[0] != row["group"] for leaf in labels):
            raise ValueError("A parent training record is attached to the wrong catalog family")
    variants, _, _ = supported_templates(catalog, config["training"],
                                         {row["group"] for row in parent if row["fixture_language"] in HOST_FIELDS})
    templates = {}
    for row in sorted(variants, key=lambda item: order(config["seed"], item["id"])):
        if (any(char.isalpha() for char in row["product_detail"])
                and row.get("training_variant") != "native caption corroborated"):
            templates.setdefault(row["expected"], row)
    raw = list(fixtures(catalog, parent, templates, blocked_leaves | {
        leaf for leaf in catalog.leaves if leaf.rpartition("/")[0] in blocked_families}, config["seed"]))
    if len(raw) < config["minimum_context_variants"]:
        raise ValueError("The compatible-family inventory cannot support the breadth target")
    choices = {row["id"]: row["required_distractors"] for row in raw}
    with TemporaryDirectory(dir=FOLDER, prefix="context-fit-fixtures-") as scratch:
        cases = [{**row, "required_distractors": choices[row["id"]], "training_variant": row["scope_evidence"]}
                 for row in physical_rows(raw, catalog, iter_file_products, Path(scratch))]
    if monotonic() >= stop or len(cases) != len(raw):
        raise TimeoutError("The complete contextual training inventory did not round-trip")
    unused = [row for row in parent if row["id"] not in used]
    ordinary = diversity_order((r for r in unused if r["expected"] and
                                r.get("training_variant") != "native caption corroborated"),
                               config["replay"], config["seed"] + 1)
    native = [r for r in unused if r["expected"] and r.get("training_variant") == "native caption corroborated"]
    controls = diversity_order((r for r in unused if not r["expected"]), config["review"], config["seed"] + 2)
    if len(ordinary) != config["replay"] or len(controls) != config["review"]:
        raise ValueError("The authorized training bank lacks required ordinary or control replay")
    records = cases + ordinary + native + controls
    ids = {row["id"] for row in records}
    if len(ids) != len(records) or used & ids:
        raise ValueError("The new context curriculum repeats a previously fitted training identifier")
    prefix = FOLDER / config["id"]
    output = prefix.with_suffix(".json")
    count = {"records": len(cases), "families": len({r["group"] for r in cases}),
             "leaves": len({r["expected"] for r in cases}), "branches": len({r["group"].split("/")[0] for r in cases})}
    report = {"dataset": persist(prefix.with_name(prefix.name + "-training.jsonl.gz"), records),
              "fixtures": persist(prefix.with_name(prefix.name + "-fixtures.jsonl.gz"), raw),
              "context": count, "total_examples": len(records), "parent_records": len(parent),
              "ordinary_replay": len(ordinary), "native_replay": len(native), "review_controls": len(controls),
              "formats": Counter(row["format"] for row in cases), "locales": Counter(row["fixture_language"] for row in cases),
              "variants": Counter(row["training_variant"] for row in cases), "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Verified {len(cases):,} contextual variants over {count['families']:,} training families",
                   breadth_datasets={"contextual variants": len(cases), "distinct families": count["families"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
