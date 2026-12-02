"""Compare 256-candidate reranking policies on matched ETIM product panels."""

import argparse
from contextlib import nullcontext
from math import log1p
from time import monotonic

from runtime.decisions import CLASS_LIMIT
from runtime.infer import blend_ranked_classes, error_result, extract_features
from tools.compare_search import original_evidence
from tools.evaluate_runtime import summary
from tools.half_confirmation import audited_feature_metrics
from tools.prepare_cases import ARTIFACTS
from tools.rank_session import chunk_scores
from tools.rank_families import family_scores
from tools.rank_lexicon import adjusted_menu, load as load_lexicon
from tools.retrieval_session import (build_menus, checked_rows, checksum, judge_menus, model_inputs,
                                     read_json, save_json, stats, title)


def role(policy, model):
    name = policy.get("judge", "incumbent")
    if name == "base":
        return model.model.disable_adapter()
    return nullcontext() if name == "incumbent" else model.use_adapter(name)


def rerank(row, scores, policy):
    locale = row["locale"].lower().split("-")[0]
    if policy.get("rank_locale", locale) != locale:
        return row["menus"]["baseline"]
    tail = policy.get("tail_only", False)
    anchor = row["predictions"]["baseline"] if tail else None
    return blend_ranked_classes(row["menus"]["wide"], scores, policy.get("prefix", 0), policy["width"],
                                policy["prior"], tail_only=tail, anchor=anchor,
                                in_order=policy.get("order") == "retrieval")


def measure(catalogs, model, rows, spec, config, lexicon=None):
    base = monotonic()
    judge_menus(catalogs, model, rows, "baseline")
    policies = config["policies"]
    confidence = {}
    scorers = list(dict.fromkeys((policy.get("scorer", "challenger"), policy.get("view", "full"))
                                 for arm, policy in policies.items()
                                 if arm != "baseline" and not policy.get("reuse") and not policy.get("family_only") and not policy.get("lexicon_only")))
    for scorer, view in scorers:
        evidence_view = [{**row, "evidence": title(row["evidence"])} for row in rows] if view == "title" else rows
        with role({"judge": scorer}, model):
            confidence[scorer, view] = chunk_scores(model, catalogs, evidence_view, "wide", config["chunk_size"])
    families = None
    if any(policy.get("family_only") or policy.get("family_weight") for policy in policies.values()):
        with model.model.disable_adapter():
            estimates = family_scores(model, catalogs, rows)
        families = []
        for row, scores in zip(rows, estimates, strict=True):
            catalog = catalogs[row["version"]]
            ranking = sorted(scores, key=scores.__getitem__, reverse=True)
            positions = {group: rank for rank, group in enumerate(ranking)}
            families.append({code: -log1p(positions.get(catalog["Class"][code]["group"], len(positions)))
                             for code in row["menus"]["wide"]})
    measurements, results = {}, {}
    for arm, policy in policies.items():
        started = monotonic()
        if previous := policy.get("reuse"):
            for row in rows:
                row["menus"][arm] = row["menus"][previous]
                row["predictions"][arm] = row["predictions"][previous]
        elif policy.get("lexicon_only"):
            display, terms = lexicon
            for row in rows:
                row["menus"][arm] = adjusted_menu(row, catalogs[row["version"]], terms, policy.get("title_hits"))
            judge_menus(display, model, rows, arm)
        elif arm != "baseline":
            scorer = policy.get("scorer", "challenger"), policy.get("view", "full")
            scores_by_case = families if policy.get("family_only") else confidence[scorer]
            if weight := policy.get("family_weight"):
                scores_by_case = [
                    {code: score + weight * group_prior[code] for code, score in scores.items()}
                    for scores, group_prior in zip(scores_by_case, families, strict=True)
                ]
            for row, scores in zip(rows, scores_by_case, strict=True):
                row["menus"][arm] = rerank(row, scores, policy)
            if policy.get("direct"):
                for row, scores in zip(rows, scores_by_case, strict=True):
                    best = row["menus"][arm][0]
                    prediction = best if scores[best] >= policy["minimum_score"] else None
                    row["predictions"][arm] = prediction
            else:
                display = lexicon[0] if policy.get("localized") else catalogs
                with role(policy, model):
                    judge_menus(display, model, rows, arm, unknown_bias=policy.get("unknown_bias", 0))
                if locale := policy.get("rank_locale"):
                    for row in rows:
                        if row["locale"].lower().split("-")[0] != locale:
                            row["predictions"][arm] = row["predictions"]["baseline"]
            if policy.get("gate") == "tail_override":
                for row, scores in zip(rows, scores_by_case, strict=True):
                    selected = row["predictions"][arm]
                    incumbent = row["predictions"]["baseline"]
                    tail = row["menus"]["wide"][CLASS_LIMIT:]
                    if selected not in tail or (scores[selected] < max(
                        policy["minimum_score"], scores.get(incumbent, float("-inf")) + policy["gap"]
                    )):
                        row["predictions"][arm] = incumbent
                        if incumbent and incumbent not in row["menus"][arm]:
                            row["menus"][arm] = [incumbent, *row["menus"][arm][:-1]]
        metric = stats(rows, arm)
        tail_rows = [row for row in rows if row["class_id"] in row["menus"]["wide"][CLASS_LIMIT:]]
        metric.update(tail_cases=len(tail_rows),
                      tail_offered=sum(row["class_id"] in row["menus"][arm] for row in tail_rows),
                      tail_exact=sum(row["class_id"] == row["predictions"][arm] for row in tail_rows))
        out = {"class": metric}
        if spec.get("features"):
            results[arm] = []
            for row in rows:
                release = row["version"]
                code = row["predictions"][arm]
                prod = {"product_id": row["id"], "source": row["source"], "ordinal": 1}
                if code is None:
                    outcome = error_result(prod, release, "uncertain_class", status="abstained")
                else:
                    use_incumbent = policy.get("feature_judge") != "feature_challenger"
                    feature_scope = nullcontext() if use_incumbent else model.use_adapter("feature_challenger")
                    with feature_scope:
                        outcome = extract_features(prod, release, catalogs[release], model, code, row["locale"],
                                                   row["evidence"], policy.get("feature_margin", config["feature_margin"]),
                                                   use_feature_adapter=use_incumbent,
                                                   expanded_numeric=policy.get("expanded_numeric", False))
                results[arm].append(outcome)
            outcomes = results[arm]
            out["runtime"] = summary([{**row, "measured_menu": row["menus"][arm]} for row in rows],
                                     outcomes, catalogs)
            conditional = out["runtime"].get("expected_given_correct_class", 0)
            out["runtime"]["recall_given_correct_class"] = (
                out["runtime"].get("matched_features", 0) / conditional if conditional else None
            )
            out["audited_features"] = audited_feature_metrics(rows, outcomes)
        out["seconds"] = monotonic() - started
        measurements[arm] = out
        print(spec["name"], arm, {key: val for key, val in metric.items() if key != "by_version"},
              out.get("runtime", {}), flush=True)
    elapsed = monotonic() - base
    return {"cases": len(rows), "seconds": elapsed, "paired_cases_per_minute": len(rows) * 60 / elapsed,
            "arms": measurements, "rows": rows, "results": results}


def load_inputs(config, catalogs, model):
    specifications = [(spec, checked_rows(spec)) for spec in config["panels"]]
    rows_needing_menus = [row for _, rows in specifications for row in rows if "options" not in row]
    if rows_needing_menus:
        for row, menus in zip(rows_needing_menus, build_menus(config, catalogs, model, rows_needing_menus, ["wide"]),
                              strict=True):
            row["menus"] = menus
    for _, rows in specifications:
        for row in rows:
            if "options" in row:
                row["evidence"] = original_evidence(row)
                row["menus"] = {"baseline": row["options"][:CLASS_LIMIT], "wide": row["options"]}
    return specifications


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    for path, expected in config["checkpoints"].items():
        if checksum(path) != expected:
            raise ValueError(f"Checkpoint changed: {path}")
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    model = model_inputs(config)
    if config.get("challenger_adapter"):
        model.load_inference_adapter(config["challenger_adapter"], "challenger")
    for label, path in config.get("extra_adapters", {}).items():
        model.load_inference_adapter(path, label)
    if config.get("feature_adapter"):
        model.load_feature_adapter(config["feature_adapter"])
    if config.get("feature_challenger"):
        model.load_inference_adapter(config["feature_challenger"], "feature_challenger")
    lexicon = load_lexicon(config["lexicon"], catalogs) if config.get("lexicon") else None
    destination = ARTIFACTS / f'{config["id"]}.json'
    started = monotonic()
    inputs = load_inputs(config, catalogs, model)
    panels = {}
    for spec, rows in inputs:
        panels[spec["name"]] = measure(catalogs, model, rows, spec, config, lexicon)
        save_json(destination, {"panels": panels, "complete": len(panels) == len(inputs),
                                "seconds": monotonic() - started})


if __name__ == "__main__":
    main()
