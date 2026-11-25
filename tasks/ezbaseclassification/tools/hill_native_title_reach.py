"""Measure how often native evidence presents reference prose ahead of the item title."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, complete_small_sources, pool_records
from hill_model import assert_inputs, bounded_stop
from hill_title_before_reference import title_before_reference
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.product_names import TITLE_FIELDS, normalized_name

    title_fields = {folding(key) for key in TITLE_FIELDS}
    reorder = title_before_reference
    measure = "explicit reference can be moved behind title"
    if config.get("order") == "sold_fields":
        from hill_prioritize_sold_fields import prioritize

        reorder = prioritize
        measure = "explicit sold fields can precede context"
    sources, languages = defaultdict(Counter), defaultdict(Counter)
    seen, examples = set(), []
    last_report = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, article in stream:
            if monotonic() >= stop:
                raise TimeoutError("The native field audit did not reach the registered number of groups")
            identity = (source, group)
            if identity in seen:
                raise ValueError("A supplier group appears more than once in the native audit")
            seen.add(identity)
            evidence = article["evidence"]
            fields = [part.partition(": ") for part in evidence.split(" | ")]
            title_position = next((i for i, (name, sep, value) in enumerate(fields)
                                   if sep and value and name.casefold() in TITLE_FIELDS), None)
            valid = bool(article["product_id"]) and not article["reason"]
            before_title = bool(valid and title_position is not None and any(
                COMPATIBILITY.search(value) for _, _, value in fields[:title_position]))
            reordered = valid and reorder(evidence, title_fields, normalized_name) != evidence
            for metrics in (sources[source], languages[article["language"]]):
                metrics["groups"] += 1
                metrics["valid input"] += valid
                metrics["identified title"] += bool(valid and title_position is not None)
                metrics["compatibility before product title"] += before_title
                metrics[measure] += reordered
            if (before_title or reordered) and len(examples) < 16:
                hashed = sha256(f"{source}|{group}".encode()).hexdigest()[:20]
                examples.append({"id": hashed, "source": source, "compatibility_precedes_title": before_title,
                                 "field_order_changed": reordered,
                                 "title_field": fields[title_position][0] if title_position is not None else None})
            if monotonic() - last_report > 25:
                last_report = monotonic()
                update_current(phase=f"Measured title and compatibility ordering across {len(seen):,} groups",
                               hill_metrics={"native groups inspected": len(seen)}, device="cpu")
    total = Counter()
    for stats in sources.values():
        total.update(stats)
    if len(seen) != config["expected_groups"]:
        raise ValueError("The fingerprinted native audit does not match its registered breadth")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"counts": total, "sources": sources, "languages": languages, "examples": examples,
                        "seconds": monotonic() - started})
    update_current(phase=f"Measured actual native reach on {len(seen):,} source groups", hill_metrics=dict(total),
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
