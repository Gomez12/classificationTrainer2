"""Measure sold-item and reference signals in fingerprinted supplier groups."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import heappush, heapreplace
from pathlib import Path
import re
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, FORMATS, complete_small_sources, pool_records
from hill_model import assert_inputs, bounded_stop
from hill_reference_roles import evidence_without_reference
from teacher import FOLDER, PROGRESS, RELEASE, update_current


MARKERS = {
    "explicit_reference_only": re.compile(
        r"\b(?:niet meegeleverd|not supplied|not included|non fourni|non inclus|"
        r"nicht im lieferumfang|nicht mitgeliefert)\b", re.IGNORECASE),
    "optional_or_sold_separately": re.compile(
        r"\b(?:apart (?:verkrijgbaar|te bestellen|geleverd)|afzonderlijk te bestellen|los verkrijgbaar|"
        r"sold separately|order separately|vendu(?:e)? séparément|à commander séparément|"
        r"separat (?:lieferbar|erhältlich|bestellbar|zu beziehen))\b", re.IGNORECASE),
    "compatibility": COMPATIBILITY,
    "kit_contents": re.compile(
        r"\b(?:setinhoud|inhoud (?:van de )?set|set bestaat uit|leveringsomvang|"
        r"(?:set|kit) includes|package contents|comprend les outils|contenu du kit|"
        r"satzinhalt|lieferumfang)\b", re.IGNORECASE),
    "technical_designation": re.compile(r"\b(?:DIN(?:\s+EN)?|ISO|EN(?:\s+ISO)?)\s*\d{3,6}\b", re.IGNORECASE),
    "skg": re.compile(r"\bSKG\s*(?:®\s*)?(?:\*{1,3}|[123](?!\d))", re.IGNORECASE),
}


def assess(evidence):
    signals = {name for name, pattern in MARKERS.items() if pattern.search(evidence)}
    if "explicit_reference_only" in signals and evidence_without_reference(evidence) != evidence:
        signals.add("strict_reference_filter")
    return signals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    started = monotonic()
    stop = bounded_stop(started, config, progress, reserve=30)
    sys.path.insert(0, str(RELEASE))
    source_metrics, sample = defaultdict(Counter), defaultdict(list)
    unique = set()
    last_report = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, product in stream:
            if monotonic() >= stop:
                raise TimeoutError("The scope audit requires all registered supplier groups")
            key = source, group
            if key in unique:
                raise ValueError("A supplier group appears twice in the reference scope inventory")
            unique.add(key)
            count = source_metrics[source]
            count["groups"] += 1
            if product["reason"] or not product["product_id"]:
                count["invalid_input"] += 1
                continue
            evidence = product["evidence"]
            signals = assess(evidence)
            count.update(signals)
            if signals:
                hashed = sha256(f"{config['seed']}|{source}|{group}".encode()).hexdigest()
                rank = int(hashed, 16)
                for signal in signals:
                    selected = sample[(signal, source)]
                    item = (-rank, hashed, {"id": f"native-role-{hashed[:24]}", "source": source,
                                           "format": FORMATS[progress["source_profile"][source]["format"]],
                                           "language": product["language"], "evidence": evidence,
                                           "signals": sorted(signals), "label_status": "unreviewed"})
                    if len(selected) < config["examples_per_signal_source"]:
                        heappush(selected, item)
                    elif item > selected[0]:
                        heapreplace(selected, item)
            if monotonic() - last_report > 25:
                last_report = monotonic()
                update_current(phase=f"Measured explicit product-role evidence in {len(unique):,} supplier groups",
                               hill_metrics={"native groups inspected": len(unique)}, device="cpu")
    samples = {row[1]: row[2] for heap in sample.values() for row in heap}
    archived = persist(FOLDER / f"{config['id']}-unreviewed.jsonl.gz",
                       (samples[key] for key in sorted(samples)))
    total = Counter()
    for source in source_metrics.values():
        total.update(source)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"sources": source_metrics, "counts": total, "unreviewed": archived,
                        "seconds": monotonic() - started})
    update_current(phase=f"Audited the role and standard inventory across {len(unique):,} native supplier groups",
                   hill_metrics=dict(total),
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
