"""Compare qualified prompts or candidate menus on frozen matching cases."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import LETTERS, PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import active_adapter, paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def with_departments(messages, menu, catalog, language):
    effective = "nl-NL" if language == "und" else language
    option_labels = [catalog.labels(path, catalog.language(effective, path)) for path in menu]
    roots = defaultdict(set)
    for path, labels in zip(menu, option_labels, strict=True):
        roots[literal(labels[-1])].add(path.split("/", 1)[0])
    changed = {symbol: labels[0] for symbol, labels in zip(LETTERS, option_labels)
               if labels[0] and len(roots[literal(labels[-1])]) > 1}
    if not changed:
        return messages
    body = json.loads(messages[-1]["content"])
    for symbol, department in changed.items():
        body["choices"][symbol] = f"{department} > {body['choices'][symbol]}"
    content = json.dumps(body, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    return [*messages[:-1], {**messages[-1], "content": content}]


def score(model, row, menu, messages, policy):
    if not menu:
        return {**{field: row[field] for field in ("id", "group", "expected", "kind", "format", "language",
                                                  "fixture_language")}, "menu": [], "answer": "X",
                "gap": None, "scores": {}, "prediction": None, "seconds": 0.0}
    values, elapsed = model_scores(model, [model.encode(messages)], [menu])
    return choose(top_result(row, menu, values[0], 0, elapsed), policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=28)
    checkpoint = verify_checkpoint(config["adapter"])
    cases = list(normalized_rows(config["panel"]))
    menu_map = ({row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(config["menus"])}
                if config.get("menus") else {})
    if menu_map and menu_map.keys() != {row["id"] for row in cases}:
        raise ValueError("The measured products and shortlisted options differ")
    mixed_exposure = config.get("mixed_catalog_exposure", False)
    if mixed_exposure:
        if config.get("challenger_adapter") or any(not row["id"].startswith("supplemental-offer-") for row in cases):
            raise ValueError("Mixed catalog exposure is reserved for the supplemental shortlist probes")
    else:
        verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
    previous = {row["id"]: row for row in source_rows(config["reference_trace"])} if "reference_trace" in config else {}
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    locale_matcher = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    challenger_adapter = config.get("challenger_adapter")
    if challenger_adapter:
        folder = verify_checkpoint(challenger_adapter)
        verify_panel_exposure({row["id"]: row for row in cases}, folder)
        model.model.load_adapter(folder, "challenger", local_files_only=True, torch_device="cpu")
    policy = config["rank_margins"]
    instruction = PROMPT.read_text()
    trace = FOLDER / f"{config['id']}.jsonl"
    counts, by_scope = Counter(), defaultdict(list)
    pairs = []
    with trace.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(cases):
            if monotonic() >= stop:
                break
            menu = menu_map[row["id"]] if menu_map else row["menu"]
            alternative = row["candidate_menu"] if config.get("use_candidate_menu") else menu
            for options in (menu, alternative):
                if len(options) > 8 or len(set(options)) != len(options) or set(options) - valid:
                    raise ValueError("A comparison menu has invalid catalog options")
            locale = row["language"]
            if locale == "und" and locale_matcher.match(row["evidence"]) == config["typed_choice_locale"]:
                locale = config["typed_choice_locale"]
            original = conversation({**row, "language": locale}, menu, instruction, product_type, catalog,
                                    unknown_choice_locales=config["unknown_choice_locales"])
            standard = (with_departments(original, menu, catalog, locale)
                        if config.get("reference_department_options") else original)
            alternative_evidence = row["challenger_evidence"] if config.get("use_candidate_evidence") else row["evidence"]
            qualified = original
            if menu != alternative or alternative_evidence != row["evidence"]:
                qualified = conversation({**row, "language": locale, "evidence": alternative_evidence},
                                         alternative, instruction, product_type, catalog,
                                         unknown_choice_locales=config["unknown_choice_locales"])
            if config["department_options"]:
                qualified = with_departments(qualified, alternative, catalog, locale)
            reference_key = sha256(json.dumps({"revision": progress["model"]["revision"],
                                               "checkpoint": config["adapter"]["files"], "messages": standard,
                                               "menu": menu, "policy": policy}, sort_keys=True).encode()).hexdigest()
            cached = previous.get(row["id"])
            if cached and (cached["reference_key"] != reference_key or cached["choice_locale"] != locale or
                           any(row[field] != cached[field] for field in ("group", "expected", "language", "format"))):
                raise ValueError("The cached model outcome belongs to different evidence")

            def baseline():
                return cached or score(model, row, menu, standard, policy)

            def challenger():
                if challenger_adapter:
                    with active_adapter(model.model, "challenger"):
                        return score(model, row, alternative, qualified, policy)
                return score(model, row, alternative, qualified, policy)

            if not challenger_adapter and qualified == standard:
                before = after = baseline()
            elif index % 2:
                after, before = challenger(), baseline()
            else:
                before, after = baseline(), challenger()
            scope = row.get("scope_evidence", "supplier input")
            outcome = before, after
            pairs.append(outcome)
            by_scope[scope].append(outcome)
            counts["changed_prompt_or_options"] += qualified != standard
            counts["changed_decisions"] += before["prediction"] != after["prediction"]
            evidence = {"evidence": row["evidence"]}
            if alternative_evidence != row["evidence"]:
                evidence["challenger_evidence"] = alternative_evidence
            stream.write(json.dumps({"scope": scope, **evidence, "choice_locale": locale,
                                     "reference": {**before, "choice_locale": locale, "reference_key": reference_key},
                                     "candidate": after},
                                    ensure_ascii=False) + "\n")
            stream.flush()
            if len(pairs) % 12 == 0:
                update_current(phase=f"Compared {len(pairs)} matched products", hill_metrics=dict(counts), device="cpu")
    if not pairs:
        raise TimeoutError("No paired class decisions completed")
    baseline_stats = summarize(a for a, _ in pairs)
    challenger_stats = summarize(b for _, b in pairs)
    path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "panel": config["panel"], "planned": len(cases), "counts": counts,
              "baseline": baseline_stats, "challenger": challenger_stats, "paired": paired_measures(pairs),
              "by_scope": {key: {"baseline": summarize(a for a, _ in items), "challenger": summarize(b for _, b in items)}
                           for key, items in by_scope.items()},
              "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace), "arm": "reference"},
              "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Measured {len(pairs)} matched catalog option decisions",
                   scores={"Matched catalog choice experiment": {"baseline": baseline_stats, "challenger": challenger_stats}},
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
