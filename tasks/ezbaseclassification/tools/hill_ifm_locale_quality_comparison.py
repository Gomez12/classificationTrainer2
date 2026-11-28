"""Compare actual native ifm model outcomes by same-identity language group."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def compare_configs(prior, new):
    fields = ("models", "current_catalog", "adapter", "cpu_threads", "rank_margins", "typed_choice_locale",
              "unknown_choice_locales", "locale_validation")
    if any(prior[field] != new[field] for field in fields):
        raise ValueError("Localized model results use different evaluation configuration")
    common = prior["inputs"].keys() & new["inputs"].keys()
    if any(prior["inputs"][path] != new["inputs"][path] for path in common):
        raise ValueError("Localized model results use different input fingerprints")
    shared_code = prior["implementations"].keys() & new["implementations"].keys()
    if any(prior["implementations"][path] != new["implementations"][path] for path in shared_code):
        raise ValueError("Localized model results use different evaluation implementations")


def matched_outcomes(trace, panel):
    contracts = {row["id"]: row for row in normalized_rows(panel)}
    seen = set()
    for row in source_rows(trace):
        outcome = row["reference"]
        if not (case := contracts.get(outcome["id"])):
            continue
        if (outcome["id"] in seen or row["evidence"] != case["evidence"] or outcome["menu"] != case["menu"] or
                row["choice_locale"] != case["language"] or any(outcome[field] != case[field] for field in
                ("group", "expected", "kind", "language", "format"))):
            raise ValueError("The archived language score differs from the pinned product evidence")
        seen.add(outcome["id"])
        yield case, outcome
    if seen != contracts.keys():
        raise ValueError("A localized case is missing from the exact product trace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    configs = [read_json(ROOT / config[key]["path"]) for key in ("nl_config", "new_config")]
    compare_configs(*configs)
    groups, orders = defaultdict(dict), {}
    for name in ("nl", "new"):
        for case, score in matched_outcomes(config[f"{name}_trace"], config[f"{name}_panel"]):
            group = case["translation_group_sha256"]
            locale = case["locale_view"]
            if locale in groups[group] or (group in orders and orders[group] != case["product_id"]):
                raise ValueError("One source locale repeats or changes a verified product identity")
            groups[group][locale] = score
            orders[group] = case["product_id"]
    locales = ("nl", "de", "en")
    details, counts = [], Counter()
    for identity, outcomes in groups.items():
        if group_set := set(outcomes) ^ set(locales):
            raise ValueError(f"Incomplete language group: {sorted(group_set)}")
        if len({(row["group"], row["expected"]) for row in outcomes.values()}) != 1:
            raise ValueError("The source locale changed a product's verified class or family")
        picks = {locale: outcomes[locale]["prediction"] for locale in locales}
        counts["all locales issue or review identically"] += len(set(picks.values())) == 1
        counts["all locales request review"] += all(not choice for choice in picks.values())
        details.append({"product_id": orders[identity], "expected": outcomes["nl"]["expected"], "predictions": picks,
                        "exact_offered_in": [locale for locale in locales if outcomes[locale]["expected"] in outcomes[locale]["menu"]]})
    summary = {locale: summarize(group[locale] for group in groups.values()) for locale in locales}
    paired = {locale: paired_measures((group["nl"], group[locale]) for group in groups.values()) for locale in ("de", "en")}
    result = FOLDER / f"{config['id']}.json"
    write_json(result, {"groups": len(groups), "language_views": sum(map(len, groups.values())), "by_locale": summary,
                        "paired_against_dutch": paired, "counts": counts, "outcomes": details,
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Compared language-specific outcomes within fixed supplier product identities",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
