"""Build varied reference-context training examples exclusively from eligible families."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_fit import training_order
from hill_model import assert_inputs, bounded_stop
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


NOTES = {
    "nl-NL": ("Afzonderlijk te bestellen: {}", "Montagevoorbeeld met {} (niet bij dit artikel inbegrepen)",
              "Alleen uitwisselbaar met {}, wordt apart geleverd", "{} is optioneel en valt buiten de levering"),
    "en": ("Order separately: {}", "Installation illustration includes {} (excluded from this order)",
           "The {} can be paired with this item and is sold separately", "{} is optional and ships separately"),
    "fr": ("À commander séparément : {}", "L'illustration de montage montre {} (hors fourniture)",
           "La pièce {} est compatible et vendue séparément", "{} est en option et fourni séparément"),
    "de": ("Separat bestellbar: {}", "Montageabbildung zeigt {} (nicht Bestandteil dieses Artikels)",
           "{} ist damit kompatibel und separat zu beziehen", "{} ist optional und wird separat geliefert"),
}
NOTE_FIELDS = ("Description", "Packing note", "Product note", "Reference")


def prepare(rows, catalog, blocked, seen, config):
    families = defaultdict(list)
    labels = {}
    for leaf in catalog.leaves:
        families[leaf.rpartition("/")[0]].append(leaf)
        labels[leaf] = {folding(text) for text in catalog.nodes[leaf].values()}
    scanned = Counter()

    def admissible():
        for row in rows:
            if row["group"] in blocked:
                raise ValueError("A protected family was found in the complete admissible training archive")
            if row["expected"] and row["expected"].rpartition("/")[0] != row["group"]:
                raise ValueError("A training row points to an unrelated catalog family")
            scanned["records"] += 1
            if row["fixture_language"] in NOTES:
                yield row

    schedule, planning = training_order(admissible(), config["seed"], seen, blocked, config["target_families"])
    records = []
    variants = Counter()
    for row in schedule:
        seed = config["seed"]
        leaf = row["expected"]
        language = row["fixture_language"]
        key = order(seed, row["id"])
        evidence = row["evidence"]
        pool = [path for path in families[row["group"]] if leaf and path != leaf and labels[path].isdisjoint(labels[leaf])]
        eligible = sorted(pool, key=lambda path: order(seed, path + row["id"]))
        selected = None
        if eligible and key[0] < config["contrast_buckets"]:
            selected = eligible[0]
            note = NOTES[language][key[1] % len(NOTES[language])].format(catalog.nodes[selected][language])
            field = f"{NOTE_FIELDS[key[2] % len(NOTE_FIELDS)]}: {note}"
            evidence = " | ".join((field, evidence) if key[3] % 2 else (evidence, field))
        variant = "explicit separately supplied sibling" if selected else ("unchanged positive" if leaf else "ambiguous variant")
        variants[variant] += 1
        records.append({**row, "id": f"reference-train-{len(records)+1:05}", "parent_id": row["id"],
                        "training_variant": variant, "evidence": evidence,
                        "required_distractors": [selected] if selected else []})
    if len({row["group"] for row in records}) != len(records) or variants["explicit separately supplied sibling"] == 0:
        raise ValueError("The staged curriculum lacks distinct learnable reference contrasts")
    return records, {**planning, "complete_pool_rows": scanned["records"], "variants": dict(variants),
                     "languages": dict(Counter(row["fixture_language"] for row in records)),
                     "formats": dict(Counter(row["format"] for row in records)),
                     "sources": dict(Counter(row.get("source", "retained curriculum, source filename unavailable")
                                                 for row in records)),
                     "branches": len({row["group"].partition("/")[0] for row in records})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    update_current(phase="Scanning the full admissible archive for unexposed reference-context families", device="cpu")
    catalog = Catalog(CATALOG)
    blocked = set(read_json(ROOT / config["fit_guard"])["family_ids"])
    checkpoint = verify_checkpoint(config["initial_adapter"])
    exposed = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    records, audit = prepare(normalized_rows(config["source"]), catalog, blocked, exposed, config)
    if audit["complete_pool_rows"] != config["source"]["records"]:
        raise ValueError("The eligible training scan is incomplete")
    if monotonic() >= stop:
        raise TimeoutError("The complete training preparation exceeded its bound")
    output = FOLDER / f"{config['id']}.json"
    dataset = persist(FOLDER / f"{config['id']}-training.jsonl.gz", records)
    write_json(output, {"dataset": dataset, "audit": audit, "seconds": monotonic() - started})
    update_current(phase=f"Staged supervised examples for {len(records)} admissible families",
                   breadth_datasets={"eligible pool scanned": audit["complete_pool_rows"],
                                     "new curriculum families": len(records), **audit["variants"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
