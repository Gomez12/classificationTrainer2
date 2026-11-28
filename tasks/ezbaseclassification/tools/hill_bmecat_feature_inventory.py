"""Distinguish readable article feature values from supplier classification codes."""

import argparse
from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path
import re
import sys
from time import monotonic
from unittest.mock import patch

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, RELEASE, update_current


FEATURE_GROUPS = {"ARTICLE_FEATURES", "PRODUCT_FEATURES"}
FEATURE_NAMES = ("FNAME", "FEATURE_NAME")
FEATURE_VALUES = ("FVALUE", "FEATURE_VALUE")
FEATURE_UNITS = ("FUNIT", "UNIT")
FEATURE_FIELDS = set(FEATURE_NAMES + FEATURE_VALUES + FEATURE_UNITS)
REFERENCE_GROUP_FIELDS = {"REFERENCE_FEATURE_SYSTEM_NAME", "REFERENCE_FEATURE_GROUP_ID",
                          "REFERENCE_FEATURE_GROUP_NAME", "REFERENCE_FEATURE_GROUP_CODE"}
CODE_LIKE = re.compile(r"^(?:[A-Za-z]{0,12}[\d._:/#-]+[\w._:/#-]*|[A-Z]{1,4})$")
ENUM_CODE = re.compile(r"^(?:E[VF]\d+|\d+#.+)$", re.IGNORECASE)


def readable_label(value):
    return (bool(value) and not CODE_LIKE.fullmatch(value) and len(value) <= 120
            and sum(char.isalpha() for char in value) >= 3)


def inspect_article(element, local_name, node_text):
    stats = Counter()
    labels = Counter()
    examples = []
    for group in element.iter():
        if local_name(group) not in FEATURE_GROUPS:
            continue
        stats["feature groups"] += 1
        for field in group:
            tag = local_name(field)
            if tag in REFERENCE_GROUP_FIELDS:
                stats["external classification fields"] += 1
            if tag != "FEATURE":
                continue
            values = {}
            for item in field:
                key = local_name(item)
                if key in FEATURE_FIELDS and (value := node_text(item)):
                    values.setdefault(key, []).append(value)
            names = [value for key in FEATURE_NAMES for value in values.get(key, [])]
            data = [value for key in FEATURE_VALUES for value in values.get(key, [])]
            units = [value for key in FEATURE_UNITS for value in values.get(key, [])]
            stats["features"] += 1
            stats["features without values"] += not data
            stats["features with units"] += bool(units)
            if len(set(names)) == 1 and readable_label(names[0]):
                label = names[0]
                stats["readable feature labels"] += 1
                if data and any(not ENUM_CODE.fullmatch(value) for value in data):
                    labels[label] += 1
                    stats["usable named values"] += 1
                    if len(examples) < 4:
                        examples.append({"name": label, "values": data[:3], "units": units[:2]})
                elif data:
                    stats["named values referencing opaque codes"] += 1
            elif names:
                stats["opaque or conflicting feature labels"] += 1
    return stats, labels, examples


def inspect_file(path, cap, source_reader):
    counts, fields = Counter(), Counter()
    examples = {}
    metadata = {}

    def inspect(element, _, __, ___):
        stats, labels, samples = inspect_article(element, source_reader.name, source_reader.text)
        counts["articles with feature groups"] += bool(stats["feature groups"])
        counts["articles with usable named values"] += bool(stats["usable named values"])
        counts.update(stats)
        fields.update(labels)
        for item in samples:
            if len(examples) < 20:
                examples.setdefault(item["name"], item)

    with patch.object(source_reader, "bmecat_record", inspect), closing(source_reader.bmecat_records(path, metadata)) as records:
        for _ in islice(records, cap):
            counts["article records sampled"] += 1
    return {"counts": counts, "named_fields": dict(fields.most_common(40)), "examples": list(examples.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    results = {}
    counts = Counter()
    for file in config["bmecat_files"]:
        if monotonic() >= stop:
            raise TimeoutError("Feature samples did not reach all registered BMEcat files")
        path = ROOT / config["input_directory"] / file
        result = inspect_file(path, config["articles_per_file"], downloaded_supplier)
        results[file] = result
        counts.update(result["counts"])
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"scope": "A fixed prefix of each BMEcat export. Counts describe observations, not entire files.",
                        "per_file": results, "counts": counts, "seconds": monotonic() - started})
    update_current(phase=f"Distinguished descriptive features in {len(results)} downloaded BMEcat files",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
