"""Apply verified projected outcomes to their exact broad reference snapshot."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_compose_confirmed_context import decide
from hill_evaluate import paired_measures
from hill_explicit_reference_projection import excluded_caption_projection
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def indexed_scores(traces):
    index = {}
    for trace in traces:
        for row in source_rows(trace):
            identity = row["reference"]["id"]
            if identity in index:
                raise ValueError("Repeated product identity within the recorded model outcome set")
            index[identity] = row
    return index


def comparison(records, changed_scores, catalog, matcher):
    pairs, updates, by_scope = [], [], defaultdict(list)
    seen = set()
    counts = Counter()
    for row, score in records:
        identity = row["id"]
        if score["evidence"] != row["evidence"] or score["reference"]["menu"] != row["menu"]:
            raise ValueError("The broad score and original product evidence do not match")
        original = score["reference"]
        locale = score["choice_locale"]
        outcome = original
        projected, supported = excluded_caption_projection(row["evidence"], row["menu"], catalog, matcher.agreement)
        archived = changed_scores.get(identity)
        if bool(archived) != bool(supported):
            raise ValueError("A derived-evidence score is missing or the recorded trigger differs")
        if archived:
            if (archived.get("challenger_evidence") != projected or archived["evidence"] != row["evidence"]
                    or archived["reference"] != original or archived["choice_locale"] != locale
                    or archived["candidate"]["menu"] != row["menu"]):
                raise ValueError("A derived-evidence score does not match the frozen prompt or ranked outcomes")
            seen.add(identity)
            candidate = archived["candidate"]
            if candidate["prediction"] == supported or (not candidate["prediction"] and original["prediction"] != supported):
                outcome = candidate
            else:
                counts["retained reference when projection unsupported"] += 1
            counts["excluded reference model outcome checked"] += 1
        decision, reason = decide(row, {**outcome, "choice_locale": locale}, catalog, matcher)
        if decision and decision not in row["menu"]:
            raise ValueError("The combined result uses a path outside the frozen choices")
        final = {**outcome, "prediction": decision}
        pair = original, final
        pairs.append(pair)
        by_scope[row["kind"]].append(pair)
        if decision != original["prediction"]:
            counts[reason or "excluded reference projection"] += 1
            updates.append({"id": identity, "original": original["prediction"], "prediction": decision,
                            "expected": row["expected"], "evidence": row["evidence"]})
    if seen != changed_scores.keys():
        raise ValueError("An excluded reference comparison does not belong to the full frozen panel")
    return pairs, {"by_scope": {key: measures(items) for key, items in by_scope.items()}, "changes": updates,
                   "counts": counts, **measures(pairs)}


def measures(pairs):
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs)}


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
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    combined, reports = [], {}
    families = set()
    for name, config_scope in config["cohorts"].items():
        cases = {row["id"]: row for panel in config_scope["panels"] for row in normalized_rows(panel)}
        reference = indexed_scores(config_scope["traces"])
        groups = {row["group"] for row in cases.values()}
        if reference.keys() != cases.keys() or len(groups) != len(cases) or families & groups:
            raise ValueError("The broad reference set is incomplete or repeats a family")
        families.update(groups)
        pairs, report = comparison(((row, reference[key]) for key, row in cases.items()),
                                   indexed_scores(config_scope["projected"]), catalog, matcher)
        combined.extend(pairs)
        reports[name] = report
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "records": len(combined), "families": len(families),
                        "cohorts": reports, "all": measures(combined), "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase=f"Verified full-panel effects across {len(families)} independent product families",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)},
                   device="cpu")


if __name__ == "__main__":
    main()
