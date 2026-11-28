"""Compare new menu options against exact archived candidate-arm outcomes."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_department_collision_compare import score
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components
from hill_selective_family_retry import write_trace
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def matched_cases(config):
    prior = read_json(ROOT / config["archive_config"]["path"])
    shared = ("models", "adapter", "current_catalog", "cpu_threads", "rank_margins", "unknown_choice_locales",
              "typed_choice_locale", "locale_validation")
    required = (prior["current_catalog"], prior["locale_validation"], PROMPT.relative_to(ROOT).as_posix())
    if (prior["command"][2] != "tools/hill_department_collision_compare.py" or prior["department_options"] or
            prior.get("challenger_adapter") or not prior.get("use_candidate_evidence") or not prior.get("use_candidate_menu") or
            any(prior[field] != config[field] for field in shared) or
            any(prior["inputs"][path] != config["inputs"][path] for path in required) or
            any(digest(TASK / path) != value for path, value in prior["implementations"].items())):
        raise ValueError("The archived comparator used a different model, evidence path, or configuration")
    receipt = read_json(ROOT / config["archive_score"]["path"])
    if receipt["panel"] != prior["panel"] or any(receipt["trace"][key] != config["archive_trace"][key]
                                                   for key in ("path", "sha256")):
        raise ValueError("The archived trace does not belong to the recorded score configuration")
    archive = {row["id"]: row for row in normalized_rows(prior["panel"])}
    cases = {row["id"]: row for row in normalized_rows(config["panel"])}
    if archive.keys() != cases.keys():
        raise ValueError("The two product panels describe different identities")
    seen = set()
    for item in source_rows(config["archive_trace"]):
        score = item["candidate"]
        key = score["id"]
        case, original = cases[key], archive[key]
        text = item.get("challenger_evidence", item["evidence"])
        if (key in seen or text != case["evidence"] or text != original["challenger_evidence"] or
                item["evidence"] != original["evidence"] or case["language"] != item["choice_locale"] or
                case["menu"] != score["menu"] or case["menu"] != original["candidate_menu"] or
                any(case[field] != score[field] or case[field] != original[field]
                    for field in ("group", "expected", "kind", "format", "language", "fixture_language"))):
            raise ValueError("The frozen model outcome belongs to different product evidence")
        seen.add(key)
        yield case, score
    if seen != cases.keys():
        raise ValueError("The archived candidate arm is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=25)
    cases = list(matched_cases(config))
    checkpoint = verify_checkpoint(config["adapter"])
    verify_panel_exposure({case["id"]: case for case, _ in cases}, checkpoint)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    instructions = PROMPT.read_text()
    counts, results = Counter(), []
    for row, before in cases:
        alternatives = row["candidate_menu"]
        if len(alternatives) > 8 or len(set(alternatives)) != len(alternatives) or set(alternatives) - leaves:
            raise ValueError("A challenger menu uses invalid catalogue choices")
        after = before
        if alternatives != row["menu"]:
            if monotonic() >= stop:
                raise TimeoutError("The matched archive comparison could not finish the changed menus")
            messages = conversation(row, alternatives, instructions, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])
            after = score(model, row, alternatives, messages, config["rank_margins"])
            counts["additional model forwards"] += 1
        counts["reused baseline outcomes"] += 1
        counts["changed decisions"] += before["prediction"] != after["prediction"]
        results.append({"reference": before, "candidate": after, "evidence": row["evidence"],
                        "choice_locale": row["language"], "product_id": row["product_id"]})
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panel": config["panel"], "counts": counts,
                        "baseline": summarize(row["reference"] for row in results),
                        "challenger": summarize(row["candidate"] for row in results),
                        "paired": paired_measures((row["reference"], row["candidate"]) for row in results),
                        "trace": write_trace(config["id"], results), "seconds": monotonic() - started})
    update_current(phase="Measured added qualified options against exact archived model outcomes",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
