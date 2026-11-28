"""Add precise catalog type choices from separately corroborated German source facts."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


TYPES = {
    "complete intercom kit": ("Gegensprechanlagen", "Gegensprechanlage"),
    "intercom surface housing": ("Gegensprechanlagen", "Gegensprechanlage, Zubehör"),
    "electromechanical chime": ("Gongs", "Gong"),
    "complete suspended luminaire": ("Anbauleuchten innen", "Pendelleuchte"),
    "complete vehicle charger": ("Ladegeräte für Elektrofahrzeuge", "Ladegerät für Elektroauto"),
}


def product_type(evidence):
    fields = {}
    for chunk in evidence.split(" | "):
        field, separator, value = chunk.partition(": ")
        if separator and literal(field) in {"name", "description"}:
            key = literal(field)
            if key in fields:
                return None
            fields[key] = literal(value)
    name, body = fields.get("name", ""), fields.get("description", "")
    supported = []
    if "sprechanlagenset" in name and all(part in body for part in ("set bestehend", "türstation", "türöffner")):
        supported.append("complete intercom kit")
    if ("gehäuse" in name and "aufputz-gehäuse passend für" in body and "türstation" in body
            and "material:" in body):
        supported.append("intercom surface housing")
    if "gong" in name and "klangplatte" in body and "gong" in body:
        supported.append("electromechanical chime")
    indoor = re.search(r"schutzart raumseitig:\s*(?:nach din en 60529:\s*)?ip20\b", body)
    exterior = re.search(r"\b(?:out|außen|aussen|outdoor)\b", name)
    if ("pendel" in name and "pendel-ringleuchte" in body and "montageart: pendelmontage" in body
            and indoor and not exterior):
        supported.append("complete suspended luminaire")
    if name and all(part in body for part in ("ladung nach mode 3", "ladeleistung:", "anschluss:", "wallbox")):
        supported.append("complete vehicle charger")
    return supported[0] if len(supported) == 1 else None


def paths_by_type(catalog):
    expected = {key: tuple(map(literal, labels)) for key, labels in TYPES.items()}
    result = {}
    for kind, labels in expected.items():
        matches = {path for path in catalog.leaves
                   if tuple(literal(value or "") for value in catalog.labels(path, "de")[2:]) == labels}
        if len(matches) != 1:
            raise ValueError(f"The relevant German catalog labels must uniquely identify {kind}")
        result[kind] = next(iter(matches))
    return result


def compare(config, paths):
    metrics, rows = Counter(), []
    for row in normalized_rows(config["panel"]):
        eligible = row["expected"]
        menu = row["menu"]
        kind = product_type(row["evidence"]) if row["language"] == "de" and row["format"] == "BMEcat XML" else None
        path = paths.get(kind)
        candidate = merge_menu([path], menu) if path and path not in menu else menu
        metrics.update({"records": 1, "eligible": bool(eligible), "reference exact offered": eligible in menu,
                        "candidate exact offered": eligible in candidate,
                        "changed menus": candidate != menu, "changed review controls": not eligible and candidate != menu,
                        "new exact offered": eligible in candidate and eligible not in menu,
                        "lost exact offered": eligible in menu and eligible not in candidate})
        rows.append({**row, "candidate_menu": candidate, "verified_physical_type": kind})
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    cases, metrics = compare(config, paths_by_type(catalog))
    output = FOLDER / f"{config['id']}.json"
    panel = persist(output.with_suffix(".jsonl.gz"), cases)
    write_json(output, {"catalog": catalog.version, "panel": panel, "metrics": metrics,
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Compared corroborated German product type options on exact source evidence",
                   hill_metrics=dict(metrics), provenance={"path": output.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
