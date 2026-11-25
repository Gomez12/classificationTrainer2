"""Use a constrained model choice among observed product fields to guide retrieval."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from time import monotonic

from baseline import LETTERS
from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY
from hill_evaluate import balanced_panel, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, load_components, model_scores
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from hill_reference_roles import evidence_without_reference
from teacher import FOLDER, PROGRESS, RELEASE, update_current


TYPE_FIELDS = {"kind", "product type", "product kind", "type", "producttype", "application", "toepassing"}
LEAD_SENTENCE = re.compile(r"[.!?]\s+(?=[A-ZÀ-ÖØ-Þ])")


def span_options(evidence, titles, descriptions):
    options = defaultdict(list)
    for part in evidence_without_reference(evidence).split(" | "):
        field, sep, raw = part.partition(": ")
        key = folding(field)
        if not sep or not raw:
            continue
        if key in titles:
            kind = "title"
        elif key in descriptions:
            kind = "description lead"
        elif key in TYPE_FIELDS:
            kind = "declared product kind"
        elif key.startswith(("specification", "product description", "detail", "omschrijving detail")):
            kind = "supplier specification lead"
        else:
            continue
        value = COMPATIBILITY.split(raw, maxsplit=1)[0].strip(" ,;-")
        if kind != "title":
            value = LEAD_SENTENCE.split(value, maxsplit=1)[0]
        value = value[:210].strip()
        if len(folding(value).split()) >= 1 and not re.fullmatch(r"[\s\d./-]+", value):
            options[kind].append(value)
    seen, ranked = set(), []
    for kind, spans in options.items():
        for value in spans[:2]:
            key = folding(value)
            if key not in seen:
                seen.add(key)
                ranked.append((kind, value))
    return ranked[:8]


def field_choice(model, options, instruction):
    if len(options) < 2:
        return (0 if options else None), "single or absent", 0.0
    payload = {"options": [{"choice": letter, "field": kind, "text": value}
                           for letter, (kind, value) in zip(LETTERS, options)],
               "abstain": "X"}
    body = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    encoded = model.encode([{"role": "system", "content": instruction}, {"role": "user", "content": body}])
    values, elapsed = model_scores(model, [encoded], [options])
    symbols = LETTERS[:len(options)] + "X"
    top = max(symbols, key=values[0].__getitem__)
    return (None if top == "X" else symbols.index(top)), top, elapsed


def candidate_choices(row, menu, options, selected, search, fields):
    _, _, traits = fields(row["evidence"])
    lookup = []
    for _, span in options:
        phrase = f"{span}. {traits[:110]}" if traits else span
        lookup.append([path for path, _ in search.retrieve(phrase, 55, row["language"])])
    first_title = next((i for i, (kind, _) in enumerate(options) if kind == "title"), 0)
    base_query = lookup[first_title] if lookup else []
    votes = ranked_union(((1.15 if kind == "title" else 0.82, choices)
                          for (kind, _), choices in zip(options, lookup, strict=True)))
    focus = lookup[selected] if selected is not None else []
    exactly_agreed = set(focus) & set(votes[:35])
    consensus = [leaf for leaf in ranked_union(((1, focus), (0.95, votes))) if leaf in exactly_agreed]
    arms = {"fused_eight": menu}
    for label, new in (("title", base_query), ("all_fields", votes), ("model_span", focus), ("model_agreement", consensus)):
        extra = [leaf for leaf in new if leaf not in menu][:2]
        arms[f"{label}_plus_two"] = merge_menu(menu, extra, width=10)
    return arms, focus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=32)
    adapter = config.get("adapter")
    folder = verify_checkpoint(adapter) if adapter else None
    _, _, model = load_components(progress, folder.as_posix() if folder else None)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    search = ProductSearch(catalog)
    titles = {folding(key) for key in TITLE_FIELDS}
    descriptions = {folding(key) for key in DESCRIPTION_FIELDS}
    instruction = (ROOT / config["instructions"]).read_text()
    reports = {}
    visited = 0
    last = started
    for name, cohort in config["cohorts"].items():
        source = list(normalized_rows(cohort["panel"]))
        frozen = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])}
        if len(source) != len(frozen) or {row["id"] for row in source} != frozen.keys():
            raise ValueError("The supplier evidence and comparison menus do not align")
        cases = balanced_panel(source, config["seed"], cohort["target_records"])
        if folder:
            verify_panel_exposure({row["id"]: row for row in cases}, folder)
        counts = defaultdict(lambda: defaultdict(Counter))
        reached, samples = defaultdict(set), defaultdict(list)
        used = Counter()
        recorded = 0

        def outcomes():
            nonlocal visited, last, recorded
            for row in cases:
                if monotonic() > stop:
                    break
                options = span_options(row["evidence"], titles, descriptions)
                selected, symbol, elapsed = field_choice(model, options, instruction)
                label, text = options[selected] if selected is not None else ("review", "")
                used.update([label, f"options::{len(options)}"])
                incumbent = [leaf for leaf in frozen[row["id"]] if leaf in leaves]
                arms, found = candidate_choices(row, incumbent, options, selected, search, product_fields)
                expected = row["expected"]
                for key, menu in arms.items():
                    if len(set(menu)) != len(menu) or set(menu) - leaves:
                        raise ValueError("A span route offered an invalid candidate")
                    for stratum in ("all", f"selected::{label}", f"language::{row['language']}"):
                        record_measure(counts[stratum][key], menu, incumbent, expected)
                    if expected and expected in menu:
                        reached[key].add(expected)
                if expected and expected not in incumbent:
                    bucket = "new model candidate" if expected in arms["model_span_plus_two"] else (
                             "new deterministic candidate" if expected in arms["all_fields_plus_two"] else "unresolved")
                    if len(samples[bucket]) < 15:
                        samples[bucket].append({"id": row["id"], "label": catalog.nodes[expected]["nl-NL"],
                                                "expected": expected, "selected": label, "text": text,
                                                "options": options, "span_search_rank": found.index(expected) + 1 if expected in found else None})
                visited += 1
                recorded += 1
                if monotonic() - last >= 28:
                    last = monotonic()
                    update_current(phase=f"Compared grounded span choices on {visited:,} matched products",
                                   hill_metrics={"paired products": visited, "current cohort": name}, device=model.device)
                yield {"id": row["id"], "group": row["group"], "expected": expected, "selected_field": label,
                       "selected_text": text, "symbols": symbol, "model_seconds": elapsed, "menus": arms}

        trace = persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", outcomes())
        reports[name] = {"counts": counts, "selected": used, "records": recorded, "planned": len(cases),
                         "distinct_leaves": {key: len(items) for key, items in reached.items()}, "trace": trace,
                         "examples": samples}
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "paired": visited, "panels": reports, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Measured evidence field choices across {visited:,} supplier products",
                   hill_metrics={k: val["distinct_leaves"] for k, val in reports.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
