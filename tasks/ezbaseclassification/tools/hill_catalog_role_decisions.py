"""Compare model decisions on frozen supplier-shaped catalog role and variant cases."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, diversity_order, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def sample(panel, menus, config):
    counts = config["quotas"]
    tracks = {key: [] for key in counts}
    known = {row["group"] for descriptor in config.get("exclude", ()) for row in normalized_rows(descriptor)}
    for row in panel:
        path = menus[row["id"]]
        if row["group"] in known or row["partition"] != "protected model evaluation":
            continue
        key = path["role_transform"] if row["expected"] else "review"
        if key in counts:
            tracks[key].append(row)
    selected = []
    for key, size in counts.items():
        cases = diversity_order(tracks[key], size, config["seed"], excluded=known)
        if len(cases) != size:
            raise ValueError(f"Insufficient independent products for {key}")
        known.update(row["group"] for row in cases)
        selected.append(deque(cases))
    while any(selected):
        for bucket in selected:
            if bucket:
                yield bucket.popleft()


def summarize_arm(rows):
    detailed = defaultdict(list)
    for row in rows:
        detailed[f"role::{row['role']}"].append(row)
        detailed[f"locale::{row['fixture_language']}"].append(row)
        detailed[f"format::{row['format']}"].append(row)
    return {"all": summarize(rows), "breakdown": {group: summarize(selected) for group, selected in detailed.items()},
            "distinct_exact_leaves": len({row["expected"] for row in rows
                                          if row["expected"] and row["expected"] == row["prediction"]})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=37)
    checkpoint = verify_checkpoint(config["adapter"])
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    rows = list(normalized_rows(config["panel"]))
    menu_data = {row["id"]: row for row in normalized_rows(config["menus"])}
    selected = list(sample(rows, menu_data, config))
    verify_panel_exposure({row["id"]: row for row in selected}, checkpoint)
    reference = {}
    for row in selected:
        item = menu_data[row["id"]]
        if (row["group"], row["expected"]) != (item["group"], item["expected"]):
            raise ValueError("A derived role menu belongs to another fixture")
        choices = item["menus"]["reference"], item["menus"]["sold_projection"]
        if any(len(view) > 8 or set(view) - valid or len(view) != len(set(view)) for view in choices):
            raise ValueError("A frozen trial menu contains an invalid choice")
        reference[row["id"]] = item
    frozen = persist(FOLDER / f"{config['id']}-panel.jsonl.gz", selected)
    update_current(phase=f"Opening Context 912 for {len(selected):,} protected role-stress cases",
                   hill_metrics={"paired products planned": len(selected)})
    device = config.get("device", "auto")
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device=device)
    instruction = PROMPT.read_text()
    old, new = [], []
    samples = defaultdict(list)
    changes = Counter()
    traced = FOLDER / f"{config['id']}.jsonl"
    last = started

    def prediction(row, menu):
        if not menu:
            return {**{key: row[key] for key in ("id", "group", "expected", "kind", "format",
                                                 "language", "fixture_language")},
                    "prediction": None, "answer": "X", "gap": None, "menu": [], "scores": {}, "seconds": 0}
        tokens = model.encode(conversation(row, menu, instruction, product_type, catalog,
                                           unknown_choice_locales=config["unknown_choice_locales"]))
        scores, secs = model_scores(model, [tokens], [menu])
        return choose(top_result(row, menu, scores[0], 0, secs), config["rank_margins"])

    with traced.open("x", encoding="utf-8") as out:
        for index, row in enumerate(selected):
            if monotonic() >= stop:
                break
            item = reference[row["id"]]
            base, improved = item["menus"]["reference"], item["menus"]["sold_projection"]
            text = item["projected_evidence"]
            changed = text is not None or improved != base
            if not changed:
                baseline = prediction(row, base)
                challenger = dict(baseline)
            else:
                rec = {**row, "evidence": text or row["evidence"]}
                if index % 2:
                    challenger, baseline = prediction(rec, improved), prediction(row, base)
                else:
                    baseline, challenger = prediction(row, base), prediction(rec, improved)
            both = (baseline, challenger)
            for result in both:
                result.update(role=item["role_transform"], source_basis=row["scope_evidence"],
                              layout=row["layout"], source=row["source"])
            old.append(baseline)
            new.append(challenger)
            out.write(json.dumps({"original": baseline, "role_aware": challenger}, ensure_ascii=False) + "\n")
            out.flush()
            truth = row["expected"]
            if baseline["prediction"] != challenger["prediction"]:
                group = "correct gained" if challenger["prediction"] == truth else (
                    "correct lost" if baseline["prediction"] == truth else "changed incorrect decision")
                changes.update([group])
                if len(samples[group]) < 18:
                    samples[group].append({"id": row["id"], "target": truth, "old": baseline["prediction"],
                                           "new": challenger["prediction"], "original_evidence": row["evidence"][:430],
                                           "projected_evidence": text[:430] if text else None,
                                           "target_now_offered": truth not in base and truth in improved,
                                           "role": item["role_transform"]})
            if monotonic() - last >= 30:
                last = monotonic()
                stats = summarize(new)
                update_current(phase=f"Compared {len(new):,} of {len(selected):,} protected catalog cases",
                               hill_metrics={"paired groups": len(new), "exact": stats["correct"],
                                             "wrong": stats["wrong"], "controls reviewed": stats["reviewed"]},
                               device=model.device)
    if not new:
        raise RuntimeError("No paired role decisions were scored")
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "checkpoint": config["adapter"], "device": model.device,
              "planned": len(selected), "paired": len(new),
              "baseline": summarize_arm(old), "challenger": summarize_arm(new), "changed": changes,
              "effects": paired_measures(zip(old, new, strict=True)), "examples": samples, "dataset": frozen,
              "trace": {"path": traced.relative_to(ROOT).as_posix(), "sha256": digest(traced)},
              "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Measured final model decisions on {len(new):,} independent role-stress cases",
                   hill_metrics={arm: report[arm]["all"] for arm in ("baseline", "challenger")},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
