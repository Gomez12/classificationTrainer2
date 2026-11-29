"""Audit raw DATANORM text boundaries against the same BMEcat order numbers."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_format_family_panel import inventory, source_signature
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, update_current


TRANSLITERATION = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def comparable(value):
    return literal(value).translate(TRANSLITERATION)


def compare(data, reference, stop):
    path = ROOT / data["path"]
    metrics, widths, trace = Counter(), defaultdict(Counter), []
    seen = set()
    with path.open("r", encoding="cp850", newline="") as stream:
        header = stream.readline().rstrip("\r\n")
        if not header.startswith("V"):
            raise ValueError("The fixed width check requires a DATANORM preamble")
        for line_number, line in enumerate(stream, 2):
            if monotonic() >= stop:
                raise TimeoutError("The boundary comparison did not reach the end of its source")
            if not line.startswith("A;"):
                continue
            columns = line.rstrip("\r\n").split(";")
            if len(columns) < 6 or columns[1] not in {"N", "A"}:
                continue
            sku = columns[2]
            if sku in seen:
                raise ValueError("A repeated DATANORM identifier cannot establish a title boundary")
            seen.add(sku)
            metrics["rows"] += 1
            if sku not in reference:
                metrics["no BMEcat identity"] += 1
                continue
            title, _ = source_signature(reference[sku])
            full = comparable(title)
            left, right = columns[4:6]
            if not right.strip():
                metrics["only first field"] += 1
                continue
            direct, separated = comparable(left + right), comparable(f"{left} {right}")
            direct_match, separate_match = full.startswith(direct), full.startswith(separated)
            if direct_match and separate_match:
                match = "either raw join"
            elif direct_match:
                match = "direct only"
            elif separate_match:
                match = "space only"
            else:
                match = "no full title prefix"
            width = len(left)
            widths[width][match] += 1
            metrics[match] += 1
            trace.append({"product_id": sku, "source": path.name, "line": line_number,
                          "left": left, "right": right, "width": width, "reference": title, "match": match,
                          "alphabetic_boundary": bool(left and left[-1].isalpha() and right[0].isalpha())})
    return {"header": header, "metrics": metrics, "first_field_width": dict(widths)}, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=28)
    reference, inventory_metrics = inventory(config["reference"], stop)
    details, reports = [], {}
    for name, source in config["datanorm"].items():
        reports[name], traces = compare(source, reference, stop)
        details.extend(traces)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"reference_inventory": inventory_metrics, "sources": reports,
                        "trace": persist(output.with_suffix(".jsonl.gz"), details),
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Checked exact source title boundaries against matched BMEcat articles",
                   hill_metrics={"paired text boundaries": len(details)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
