"""Prepare matched evidence without a corroborated, expressly excluded offer."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import WORDS
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_model import assert_inputs
from hill_selective_family_retry import write_trace
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import ROLE_PREFIXES
from teacher import FOLDER, RELEASE, update_current


EXCLUSION_FIELDS = {literal(values[-1]): locale for locale, values in WORDS.items()}
EXCLUSION_FIELDS.update({literal(prefix): locale for locale, (prefix, _) in zip(
    ("nl-NL", "en", "fr", "de"), ROLE_PREFIXES, strict=True)})


def excluded_caption_projection(evidence, menu, catalog, agreement):
    fields = evidence.split(" | ")
    marked = []
    for position, chunk in enumerate(fields):
        key, _, description = chunk.partition(": ")
        if literal(key) not in agreement.descriptions:
            continue
        marker, separator, value = description.partition(": ")
        if separator and (locale := EXCLUSION_FIELDS.get(literal(marker))):
            marked.append((position, locale, literal(value.strip())))
    if len(marked) != 1:
        return evidence, None
    position, locale, caption = marked[0]
    supplied = agreement.inspect(evidence).corroborated
    captions = {caption, caption.removesuffix(".")}
    if not caption or supplied not in menu or literal(catalog.labels(supplied, locale)[-1]) in captions:
        return evidence, None
    family = supplied.rpartition("/")[0]
    excluded = [path for path in menu if path != supplied and path.rpartition("/")[0] == family
                and literal(catalog.labels(path, locale)[-1]) in captions]
    if len(excluded) != 1:
        return evidence, None
    return " | ".join(fields[:position] + fields[position + 1:]), supplied


def prepare(panels, catalog, agreement):
    counts, examples, selected = Counter(), [], []
    ids = set()
    for panel in panels:
        for row in normalized_rows(panel):
            if row["id"] in ids:
                raise ValueError("Duplicate article identity in the frozen references")
            ids.add(row["id"])
            projected, corroborated = excluded_caption_projection(row["evidence"], row["menu"], catalog, agreement)
            counts["records scanned"] += 1
            if not corroborated:
                continue
            item = {**row, "challenger_evidence": projected, "corroborated_option": corroborated}
            selected.append(item)
            counts["derived evidence"] += 1
            counts["review controls that would be transformed"] += not bool(row["expected"])
            counts["reference labels disagree with corroboration"] += bool(row["expected"] and row["expected"] != corroborated)
            if len(examples) < 10:
                examples.append({field: item[field] for field in ("id", "evidence", "challenger_evidence", "corroborated_option")})
    return selected, counts, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    results = {}
    for name, cohort in config["cohorts"].items():
        rows, counts, examples = prepare(cohort["panels"], catalog, agreement)
        if not rows:
            results[name] = {"counts": counts, "examples": examples}
            continue
        scores = {}
        for trace in cohort["traces"]:
            for score in source_rows(trace):
                if score["id"] in scores:
                    raise ValueError("A reference score is listed twice")
                scores[score["id"]] = score
        if len(scores) != counts["records scanned"]:
            raise ValueError("The reference scores are incomplete for the frozen panel")
        prior = []
        for row in rows:
            score = scores[row["id"]]
            if any(row[key] != score[key] for key in ("group", "expected", "language", "format", "menu")):
                raise ValueError("The prior score belongs to different frozen evidence")
            prior.append({"reference": score})
        prefix = f"{config['id']}-{name}"
        results[name] = {"panel": persist(FOLDER / f"{prefix}.jsonl.gz", rows),
                         "reference_trace": {**write_trace(prefix, prior), "arm": "reference"},
                         "counts": counts, "examples": examples}
    report = FOLDER / f"{config['id']}.json"
    transformed = {name: item["counts"]["derived evidence"] for name, item in results.items()}
    write_json(report, {"catalog": catalog.version, "cohorts": results, "seconds": monotonic() - started})
    update_current(phase=f"Found {sum(transformed.values())} cases with an expressly excluded offered sibling",
                   hill_metrics=transformed, provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
