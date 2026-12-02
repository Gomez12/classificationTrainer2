"""Freeze a source-based 200-choice test with clearly separate product mentions."""

import argparse
from collections import Counter
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, WIDTH
from teacher_wide_order_stability import rotate


SEPARATELY = {
    "nl-NL": "Afzonderlijk artikel, niet inbegrepen",
    "de": "Separater Artikel, nicht im Lieferumfang enthalten",
    "en": "Separate article, excluded from this sale",
    "fr": "Article séparé, non compris dans cette livraison",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected the fixed 200 candidates")

    catalog = Catalog(ROOT / config["catalog"])
    records = read_json(ROOT / config["source"])
    rows = []
    for source in records:
        expected, menu, locale = source["expected"], source["paths"], source["language"]
        if not expected or expected not in menu or len(menu) != WIDTH or len(set(menu)) != WIDTH:
            raise ValueError("Expected an exact reference inside the fixed 200 choices")
        family = expected.rsplit("/", 1)[0]
        other = next((path for path in menu if path != expected and path.rsplit("/", 1)[0] == family), None)
        if other is None:
            section = family.rsplit("/", 1)[0]
            other = next((path for path in menu if path != expected and path.rsplit("/", 2)[0] == section), None)
        if other is None:
            continue
        caption = catalog.labels(other, locale)[-1]
        if not caption:
            continue
        evidence = f"{source['evidence']} | {SEPARATELY[locale]}: {caption}"
        rows.append({**source, "evidence": evidence, "separate_path": other})
    output = ROOT / config["output"]
    files = {}
    for label, board in (("original_order", rows), ("alternate_order", rotate(rows, config["rotation_seed"]))):
        path = output.with_name(f"{output.stem}-{label}.json")
        write_json(path, board)
        files[label] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    write_json(output, {"width": WIDTH, "scope": "Diagnostic rewording on previously measured real source families",
                        "families": len(rows), "formats": Counter(row["format"] for row in rows),
                        "languages": Counter(row["language"] for row in rows), "artifacts": files})


if __name__ == "__main__":
    main()
