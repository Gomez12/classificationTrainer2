"""Measure real applicability of strict item role handling and nearby source patterns."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import complete_small_sources, pool_records
from hill_model import assert_inputs, bounded_stop
from hill_native_role_inventory import assess
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


SUPPLY_HINT = re.compile(r"\b(?:geleverd artikel|geleverd wordt|leveringsomvang|supplied item|scope of delivery|"
                         r"article livr[ée]|fourni avec|gelieferter artikel|lieferumfang)\b", re.I)
NEGATIVE_HINT = re.compile(r"\b(?:niet meegeleverd|niet inbegrepen|exclusief|not supplied|not included|without|"
                           r"non fourni|non inclus|sans|nicht mitgeliefert|nicht enthalten|ohne)\b", re.I)


def signals(evidence, title_fields):
    titles, excluded = set(), []
    positive = []
    for part in evidence.split(" | "):
        field, separator, text = part.partition(": ")
        if not separator or not text:
            continue
        if field.casefold() in title_fields:
            titles.add(text.casefold())
        if NEGATIVE_HINT.search(text):
            excluded.append(field.casefold())
        if SUPPLY_HINT.search(text) or SUPPLY_HINT.search(field):
            positive.append(field.casefold())
    values = assess(evidence)
    if excluded:
        values.add("wording with an exclusion")
    if positive:
        values.add("wording with a supply cue")
    if excluded and positive:
        values.add("supply and exclusion wording")
    if excluded and len(titles) == 1:
        values.add("one title with exclusion wording")
    if len(titles) == 1 and (positive and len(set(positive)) == 1):
        values.add("one title with one supply field")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_evidence import literal
    from agenttrained.runtime.supplied_fields import sold_item_projection
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    titles = {literal(name) for name in TITLE_FIELDS}
    descriptions = {literal(name) for name in DESCRIPTION_FIELDS}
    source_metrics, examples = defaultdict(Counter), defaultdict(list)
    seen = set()
    updated = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, item in stream:
            if monotonic() >= stop:
                raise TimeoutError("The registered supplier applicability audit was incomplete")
            key = source, group
            if key in seen:
                raise ValueError("Repeated supplier group")
            seen.add(key)
            counts = source_metrics[source]
            counts["groups"] += 1
            if not item["product_id"] or item["reason"]:
                counts["invalid input"] += 1
                continue
            evidence = item["evidence"]
            _, _, action, _ = sold_item_projection(evidence, titles, descriptions)
            names = signals(evidence, titles)
            counts.update(names)
            if action != "unchanged":
                counts[action] += 1
            for signal in ("supply and exclusion wording", "one title with one supply field", "explicit reference only", action):
                if (signal in names or signal == action != "unchanged") and len(examples[signal]) < 24:
                    examples[signal].append({"id": sha256(f"{source}|{group}".encode()).hexdigest()[:20],
                                             "source": source, "language": item["language"], "evidence": evidence[:900]})
            if monotonic() - updated >= 28:
                updated = monotonic()
                update_current(phase=f"Checked actual item-role applicability across {len(seen):,} supplier groups",
                               hill_metrics={"native source groups": len(seen)}, device="cpu")
    if len(seen) != config["expected_groups"]:
        raise ValueError("Supplier role audit did not match the recorded group inventory")
    totals = Counter()
    for profile in source_metrics.values():
        totals.update(profile)
    receipt = FOLDER / f"{config['id']}.json"
    report = {"totals": totals, "source_metrics": source_metrics, "examples": examples,
              "seconds": monotonic() - started,
              "scope": "Unlabeled applicability only. Wording counts do not validate an item transformation."}
    write_json(receipt, report)
    update_current(phase=f"Measured actual supplied-field scope across {len(seen):,} native groups",
                   hill_metrics=dict(totals), provenance={"path": receipt.relative_to(ROOT).as_posix(),
                                                           "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
