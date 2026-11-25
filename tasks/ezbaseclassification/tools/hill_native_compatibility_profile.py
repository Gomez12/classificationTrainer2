"""Describe supplier compatibility fields and variant evidence without assigning labels."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import heappush, heapreplace
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_datasets import folding
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, complete_small_sources, pool_records
from hill_host_context_menus import HOST_FIELDS
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, RELEASE, update_current


PROSE = re.compile(r"\b(?:convient (?:au|aux|à)|compatible avec|passend op|geschikt voor|"
                   r"suitable for|fits (?:on|the)|compatible with|passend für|geeignet für)\b", re.IGNORECASE)
QUALIFIERS = {
    "material": {"material", "materiaal", "matière", "matériau", "werkstoff", "materiaal kwaliteit"},
    "finish": {"finish", "afwerking", "oppervlaktebescherming", "oberfläche", "traitement de surface"},
    "variant": {"uitvoering", "version", "variante", "ausführung", "type d article", "uitvoering product"},
    "standard": {"norm", "normering", "standard", "norme"},
    "thread or fit": {"draad", "schroefdraad", "aansluiting", "gewinde", "thread", "filetage", "raccordement"},
}
FIELD_QUALIFIER = {folding(name): kind for kind, values in QUALIFIERS.items() for name in values}


def evidence_roles(evidence, title_fields, description_fields):
    roles, qualifiers = set(), set()
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        field = folding(key)
        if field in HOST_FIELDS:
            roles.add("dedicated host field")
        if field in FIELD_QUALIFIER:
            qualifiers.add(FIELD_QUALIFIER[field])
        if COMPATIBILITY.search(value) or PROSE.search(value):
            if field in title_fields:
                roles.add("title application or compatibility")
            elif field in description_fields or field.startswith("specification"):
                roles.add("prose application or compatibility")
            elif field not in HOST_FIELDS:
                roles.add("other qualified field")
    return roles, qualifiers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    title_fields, description_fields = ({folding(key) for key in fields}
                                        for fields in (TITLE_FIELDS, DESCRIPTION_FIELDS))
    source_stats, samples = defaultdict(Counter), defaultdict(list)
    seen = set()
    latest = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, article in stream:
            if monotonic() >= stop:
                raise TimeoutError("The complete fingerprinted supplier layout audit did not finish")
            identity = source, group
            if identity in seen:
                raise ValueError("Duplicate native source group in the layout audit")
            seen.add(identity)
            counter = source_stats[source]
            counter["groups"] += 1
            if article["reason"] or not article["product_id"]:
                counter["invalid"] += 1
                continue
            roles, qualifiers = evidence_roles(article["evidence"], title_fields, description_fields)
            if roles:
                counter["with role cue"] += 1
                counter.update(roles)
                counter["with role and structured qualifier"] += bool(qualifiers)
                counter.update(f"qualifier::{item}" for item in qualifiers)
                key = sha256(f"{config['seed']}|{source}|{group}".encode()).hexdigest()
                sample = {"id": f"native-context-{key[:24]}", "source": source, "language": article["language"],
                          "roles": sorted(roles), "qualifiers": sorted(qualifiers),
                          "evidence": article["evidence"], "label_status": "unreviewed"}
                rank = -int(key, 16)
                for item in roles:
                    bucket = samples[source, item]
                    if len(bucket) < config["examples_per_source_and_role"]:
                        heappush(bucket, (rank, key, sample))
                    elif rank > bucket[0][0]:
                        heapreplace(bucket, (rank, key, sample))
            if monotonic() - latest > 25:
                latest = monotonic()
                update_current(phase=f"Profiled compatibility and variants across {len(seen):,} native groups",
                               hill_metrics={"native groups measured": len(seen)}, device="cpu")
    if len(seen) != config["expected_groups"]:
        raise ValueError("The expected fingerprinted supplier scope changed")
    chosen = {key: row for bucket in samples.values() for _, key, row in bucket}
    output = FOLDER / f"{config['id']}.json"
    rows = persist(FOLDER / f"{config['id']}-examples.jsonl.gz", (chosen[key] for key in sorted(chosen)))
    total = Counter()
    for values in source_stats.values():
        total.update(values)
    write_json(output, {"counts": total, "sources": source_stats, "unreviewed_examples": rows,
                        "seconds": monotonic() - started})
    update_current(phase=f"Profiled input layouts for all {len(seen):,} supplier groups",
                   hill_metrics=dict(total), provenance={"path": output.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
