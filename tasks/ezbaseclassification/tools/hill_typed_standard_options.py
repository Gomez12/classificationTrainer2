"""Reserve catalog options for a narrow, explicitly named product standard."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


CODE = r"(?:(?:DIN )?(?:EN )?ISO|DIN) [0-9]+(?:-[0-9]+)?"
NAMED_STANDARD = re.compile(rf"{CODE}(?: \({CODE}\))?$", re.IGNORECASE)
CAPTION_STANDARD = re.compile(rf"(?<![\w-]){CODE}(?![\w-])", re.IGNORECASE)


def typed_codes(evidence):
    values = set()
    for chunk in evidence.split(" | "):
        key, separator, value = chunk.partition(": ")
        if separator and literal(key) == "standard" and value:
            values.add(value)
    if len(values) != 1:
        return ()
    text = next(iter(values))
    if not NAMED_STANDARD.fullmatch(text):
        return ()
    return tuple(literal(match[0]) for match in CAPTION_STANDARD.finditer(text))


def matched_paths(catalog):
    index = defaultdict(list)
    for path in catalog.leaves:
        for locale in catalog.languages:
            caption = catalog.labels(path, locale)[-1]
            for code in {literal(match[0]) for match in CAPTION_STANDARD.finditer(caption or "")}:
                index[locale, code].append(path)
    return index


def revised_menu(menu, codes, index, locale):
    matches = {path for code in codes for path in index[locale, code]}
    if (not matches or len(matches) > 3 or matches.intersection(menu)
            or len({path.rpartition("/")[0] for path in matches}) != 1):
        return menu, ()
    inserted = tuple(sorted(matches))
    return [*inserted, *menu][:8], inserted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    index = matched_paths(catalog)
    rows, changes, counts = [], [], Counter()
    for row in normalized_rows(config["panel"]):
        text = row[config["evidence_field"]]
        codes = typed_codes(text)
        menu = row[config["menu_field"]]
        new_menu, inserted = revised_menu(menu, codes, index, row["language"])
        if len(new_menu) != len(set(new_menu)) or len(new_menu) > 8 or set(new_menu) - catalog.nodes.keys():
            raise ValueError("The verified-standard candidate menu violates catalog option bounds")
        counts["compared"] += 1
        counts["reference exact choice"] += row["expected"] in menu
        counts["candidate exact choice"] += row["expected"] in new_menu
        counts["changed menu"] += bool(inserted)
        if inserted:
            changes.append({"id": row["id"], "codes": codes, "inserted": inserted,
                            "removed": [path for path in menu if path not in new_menu]})
        rows.append({**row, "original_evidence": row["evidence"], "evidence": text,
                     "menu": menu, "candidate_menu": new_menu})
    path = FOLDER / f"{config['id']}.json"
    panel = persist(FOLDER / f"{config['id']}-verified-standard-options.jsonl.gz", rows)
    report = {"catalog": catalog.version, "panel": panel, "counts": counts, "changes": changes,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Compared literal named-standard options for {len(rows)} product records",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
                   device="cpu")


if __name__ == "__main__":
    main()
