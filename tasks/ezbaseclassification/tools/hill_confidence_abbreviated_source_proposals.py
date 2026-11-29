"""Sample unscored real short-description records with independently richer source views."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from hill_confidence_fit import rows
from hill_confidence_format_family_panel import inventory, source_signature, title_group
from hill_datanorm_text_join_trial import compare_file
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.datanorm_text import finish_title_token
from teacher import FOLDER, PROGRESS, update_current

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def proposal_pool(config, catalog, complete, short, stop, reconstructed):
    previous = [row for panel in config["excluded_panels"] for row in rows(panel)]
    excluded_ids = {row.get("product_id") for row in previous}
    excluded_families = {row["expected"].rpartition("/")[0] for row in previous if row.get("expected")}
    excluded_titles = {row.get("type_group") for row in previous} | {row.get("title_group") for row in previous}
    captions, results = CaptionIndex(catalog), defaultdict(list)
    counts = Counter()
    for sku in complete.keys() & short.keys():
        if monotonic() >= stop:
            raise TimeoutError("The registered short and full source comparison did not finish")
        if sku in excluded_ids:
            continue
        rich, brief = complete[sku], short[sku]
        if reconstructed and reconstructed[sku].evidence == brief.evidence:
            continue
        if (len(brief.evidence) > config["short_maximum"] or len(rich.evidence) < config["full_minimum"]
                or len(brief.evidence) / len(rich.evidence) > config["max_length_ratio"]):
            continue
        title, _ = source_signature(rich)
        type_group = title_group(title, sku)
        if not type_group or type_group in excluded_titles:
            continue
        before = captions.match(rich.evidence)
        after = captions.match(brief.evidence)
        full_hint, short_hint = before[0] if before else None, after[0] if after else None
        hints = {path.rpartition("/")[0] for path in (full_hint, short_hint) if path}
        if hints & excluded_families:
            continue
        pair = full_hint or short_hint
        family = pair.rpartition("/")[0] if pair else type_group
        if before and after:
            mode = "same hint" if full_hint == short_hint else "different hints"
        elif before or after:
            mode = "full hint" if before else "short hint"
        else:
            mode = "no caption hint"
        counts[mode] += 1
        identity = sha256(f"{config['manufacturer']}|{sku}".encode()).hexdigest()
        item = {"id": f"short-source-{identity[:24]}", "product_id": sku, "group_hash": identity,
                "type_group": type_group, "reason": mode, "full_hint": full_hint, "short_hint": short_hint}
        results[mode].append((order(config["seed"], identity), family, item, rich, brief))
    return results, counts


def choose(config, pool):
    queues = {mode: deque(sorted(options, key=lambda entry: (entry[0], entry[2]["id"]))) for mode, options in pool.items()}
    used_families, used_titles = set(), set()
    active = deque(sorted(queues))
    selected, per_mode = [], Counter()
    while active and len(selected) < config["target"]:
        mode = active.popleft()
        options = queues[mode]
        limit = config["unknown_title_limit"] if mode == "no caption hint" else config["target"]
        if per_mode[mode] >= limit:
            continue
        while options:
            _, family, proposal, complete, brief = options.popleft()
            title = proposal["type_group"]
            if family in used_families or title in used_titles:
                continue
            used_families.add(family)
            used_titles.add(title)
            per_mode[mode] += 1
            selected.append((proposal, complete, brief))
            break
        if options:
            active.append(mode)
    return selected


def measured_menus(config, catalog, proposals, stop, reconstructed):
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    auxiliary = config.get("auxiliary_view", "datanorm")
    for proposal, full, short in proposals:
        views = {}
        items = {"bmecat": full, auxiliary: short}
        if reconstructed:
            items["datanorm-token"] = reconstructed[proposal["product_id"]]
        for format_name, product in items.items():
            if monotonic() >= stop:
                raise TimeoutError("The registered native candidate menus did not finish")
            row = vars(product)
            source = auxiliary if format_name == "datanorm-token" else format_name
            views[format_name] = {
                **row, "source_path": config["sources"][source]["path"], "format": format_name,
                "menu": candidate_menus(row, menu_views(weighted, row, terms, evidence_terms),
                                        lexical, roles, product_fields)["fused_eight"],
            }
        yield {**proposal, "views": views, "label_status": "unreviewed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=28)
    catalog = load_reference("cpu")[2]
    auxiliary = config.get("auxiliary_view", "datanorm")
    rich, rich_totals = inventory(config["sources"]["bmecat"], stop)
    brief, short_totals = inventory(config["sources"][auxiliary], stop)
    if expected := config.get("expected_locales"):
        for key, records in (("bmecat", rich), (auxiliary, brief)):
            if not records or {record.language for record in records.values()} != {expected[key]}:
                raise ValueError(f"The original source locale differs from the registered view: {key}")
    reconstructed = None
    if config.get("with_token_repair"):
        reconstructed, _ = compare_file(ROOT / config["sources"][auxiliary]["path"], stop, finish_title_token)
    pool, counts = proposal_pool(config, catalog, rich, brief, stop, reconstructed)
    proposals = list(measured_menus(config, catalog, choose(config, pool), stop, reconstructed))
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "same_id_groups": len(rich.keys() & brief.keys()),
                        "inventories": {"bmecat": rich_totals, auxiliary: short_totals},
                        "qualified_strata": counts, "selected_strata": Counter(row["reason"] for row in proposals),
                        "panel": persist(output.with_suffix(".jsonl.gz"), proposals),
                        "training_eligible": False, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Prepared unscored same-identity long and abbreviated input proposals",
                   hill_metrics={"unreviewed source pairs": len(proposals)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
