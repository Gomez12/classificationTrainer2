"""Offer additional choices across verified source locales without changing product evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_ifm_locale_quality_comparison import compare_configs, matched_outcomes
from hill_model import assert_inputs
from hill_native_retrieval import merge_menu
from hill_selective_family_retry import write_trace
from teacher import FOLDER, update_current


def prepare(config):
    old, new = (read_json(ROOT / config[key]["path"]) for key in ("nl_config", "new_config"))
    compare_configs(old, new)
    groups = defaultdict(dict)
    for arm in ("nl", "new"):
        for row, score in matched_outcomes(config[f"{arm}_trace"], config[f"{arm}_panel"]):
            locale = row["locale_view"]
            group = groups[row["translation_group_sha256"]]
            if locale in group:
                raise ValueError("The same product locale was presented twice")
            group[locale] = row, score
    counts, offers = Counter(), defaultdict(Counter)
    cases, cached = [], []
    for views in groups.values():
        if set(views) != {"nl", "de", "en"} or len({case["product_id"] for case, _ in views.values()}) != 1:
            raise ValueError("The merged menus do not represent the same verified source ID")
        for locale, (row, original) in views.items():
            menu = row["menu"]
            other = [views[tag][0]["menu"][:2] for tag in sorted(views) if tag != locale]
            candidate = merge_menu(menu[:4], *other, menu)
            changed = menu != candidate
            expected = row["expected"]
            offers[locale]["changed menus"] += changed
            offers[locale]["exact available before"] += bool(expected and expected in menu)
            offers[locale]["exact available after"] += bool(expected and expected in candidate)
            counts["changed menus"] += changed
            counts["lost local exact options"] += bool(expected and expected in menu and expected not in candidate)
            cases.append({**row, "challenger_evidence": row["evidence"], "candidate_menu": candidate,
                          "original_scope_evidence": row["scope_evidence"], "scope_evidence": locale})
            cached.append({"reference": original})
    return cases, cached, counts, offers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    cases, cached, counts, offers = prepare(config)
    result = FOLDER / f"{config['id']}.json"
    panel = persist(result.with_suffix(".jsonl.gz"), cases)
    reference = {**write_trace(f"{config['id']}-reference", cached), "arm": "reference"}
    write_json(result, {"panel": panel, "reference_trace": reference, "counts": counts,
                        "by_locale": offers, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Compared verified cross-locale product options with the original menus",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
