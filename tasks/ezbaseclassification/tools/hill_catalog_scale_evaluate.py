"""Score current catalog positives and ambiguity controls with a frozen fitted model."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from catalog_coverage import LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def freeze(config, checkpoint):
    excluded = set()
    for descriptor in config.get("exclude", ()):
        for row in normalized_rows(descriptor):
            excluded.add(row["group"])
    groups = set(read_json(ROOT / config["guard"])["family_ids"]) - excluded
    tracks = defaultdict(list)
    seen = set()
    for row in normalized_rows(config["panel"]):
        if row["id"] in seen:
            raise ValueError("The source panel has repeated IDs")
        seen.add(row["id"])
        if row["group"] in groups:
            key = (row["caption_resolution"], row["group"].split("/", 1)[0], row["fixture_language"])
            priority = sha256(f"{config['seed']}|{row['id']}".encode()).hexdigest()
            tracks[key].append((priority, row))
    tracks = {key: deque(row for _, row in sorted(rows)) for key, rows in tracks.items()}
    kinds = {kind: deque(sorted(key for key in tracks if key[0] == kind))
             for kind in ("unique", "ambiguous")}
    targets = Counter({"unique": config["target_records"], "ambiguous": config["controls_target"]})
    stride = max(1, (targets["unique"] + targets["ambiguous"]) // max(1, targets["ambiguous"]))
    picked = []
    used = set()
    while sum(targets.values()):
        kind = "ambiguous" if targets["ambiguous"] and (len(picked) % stride == 0 or not targets["unique"]) else "unique"
        queue = kinds[kind]
        while queue:
            key = queue.popleft()
            track = tracks[key]
            while track and track[0]["group"] in used:
                track.popleft()
            if track:
                row = track.popleft()
                used.add(row["group"])
                picked.append(row)
                targets[kind] -= 1
                if track:
                    queue.append(key)
                break
        else:
            raise ValueError(f"Too few independently sourced {kind} catalog families")
    verify_panel_exposure({row["id"]: row for row in picked}, checkpoint)
    return picked


def measure(rows):
    report = {"all": summarize(rows), "distinct_exact_leaves": len({row["expected"] for row in rows
                                                                     if row["expected"] and row["prediction"] == row["expected"]})}
    for field in ("fixture_language", "format", "scope_evidence"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        report[field] = {key: summarize(value) for key, value in groups.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_ambiguity import ambiguous_literal
    from agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    checkpoint = verify_checkpoint(config["adapter"])
    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    extra_titles = {literal(labels[0]) for labels in LOCALIZED.values()}
    agreement = CaptionAgreement(catalog, set(TITLE_FIELDS) | extra_titles, DESCRIPTION_FIELDS)

    def guarded(evidence, result):
        return result.reason == "ambiguous caption" and ambiguous_literal(
            evidence, result.paths, agreement.names, agreement.descriptions, agreement.order_fields, extra_titles)

    applicability = defaultdict(Counter)
    for label, descriptor in config["native"].items():
        for row in normalized_rows(descriptor):
            signal = agreement.inspect(row["evidence"])
            applicability[label].update({"groups": 1, "guard": guarded(row["evidence"], signal)})
    rows = freeze(config, checkpoint)
    dataset = persist(FOLDER / f"{config['id']}-panel.jsonl.gz", rows)
    update_current(phase=f"Froze {len(rows):,} independent current-catalog cases. Loading the fitted model.",
                   hill_metrics={"frozen current catalog families": len(rows)}, device="mps")
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix())
    instruction = PROMPT.read_text()
    reference, candidate = [], []
    examples = defaultdict(list)
    trace_path = FOLDER / f"{config['id']}.jsonl"
    last_update = monotonic()
    with trace_path.open("x", encoding="utf-8") as trace:
        for row in rows:
            if monotonic() >= stop:
                break
            menu = row["menus"]["reduced_catalog_eight"]
            if len(set(menu)) != len(menu) or set(menu) - leaves:
                raise ValueError("Invalid current-catalog candidate menu")
            signal = agreement.inspect(row["evidence"])
            if row["expected"] and signal.paths != (row["expected"],):
                raise ValueError("An exact case no longer agrees with the catalog captions")
            if not row["expected"] and (row["original_leaf"] not in signal.paths or len(signal.paths) < 2):
                raise ValueError("A control no longer has competing official captions")
            if menu:
                encoded = model.encode(conversation(row, menu, instruction, product_type, catalog,
                                                   unknown_choice_locales=config["unknown_choice_locales"]))
                scores, elapsed = model_scores(model, [encoded], [menu])
                model_result = choose(top_result(row, menu, scores[0], 0, elapsed), config["rank_margin_policy"])
            else:
                model_result = {**{key: row[key] for key in ("id", "group", "expected", "kind", "fixture_language",
                                                            "format", "language")},
                                "prediction": None, "answer": "X", "gap": None, "menu": [], "scores": {}, "seconds": 0}
            model_result.update(scope_evidence=row["scope_evidence"], source=row["source"],
                                paths_supported=signal.paths)
            gate = guarded(row["evidence"], signal)
            new = {**model_result, "prediction": None if gate else model_result["prediction"], "guard": gate}
            reference.append(model_result)
            candidate.append(new)
            trace.write(json.dumps({"fitted": model_result, "guarded": new}, ensure_ascii=False) + "\n")
            trace.flush()
            if model_result["prediction"] != row["expected"]:
                reason = ("ambiguous leaf issued" if not row["expected"] else "expected absent" if row["expected"] not in menu
                          else "model reviewed exact case" if not model_result["prediction"] else "wrong leaf")
                if len(examples[reason]) < 18:
                    examples[reason].append({"id": row["id"], "expected": row["expected"], "evidence": row["evidence"],
                                             "prediction": model_result["prediction"], "alternatives": signal.paths,
                                             "guard": gate, "menu": menu})
            if monotonic() - last_update >= 30:
                last_update = monotonic()
                report = summarize(candidate)
                update_current(phase=f"Compared model decisions on {len(candidate):,} of {len(rows):,} catalog families",
                               hill_metrics={"paired cases": len(candidate), "exact classifications": report["correct"],
                                             "correct reviews": report["reviewed"], "wrong classifications": report["wrong"]},
                               device=model.device)
    if not candidate:
        raise RuntimeError("No current catalog cases were evaluated")
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "planned": len(rows), "paired": len(candidate), "frozen": dataset,
              "checkpoint": config["adapter"], "incumbent": measure(reference), "challenger": measure(candidate),
              "paired_results": paired_measures(zip(reference, candidate)), "native_applicability": applicability,
              "examples": examples, "trace": {"path": trace_path.relative_to(ROOT).as_posix(), "sha256": digest(trace_path)},
              "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Measured model and ambiguity-aware decisions on {len(candidate):,} catalog families",
                   hill_metrics={arm: report[arm]["all"] for arm in ("incumbent", "challenger")},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
