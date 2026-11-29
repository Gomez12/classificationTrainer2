"""Prepare source-matched choice inputs and freeze reviewed DATANORM constraints."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_format_family_panel import inventory
from hill_datanorm_text_join_trial import compare_file
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, update_current

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def prepare(config, catalog, stop):
    known = {row["id"]: row for row in rows(config["known_anchors"])}
    original, _ = inventory(config["original"], stop)
    rich, _ = inventory(config["full"], stop)
    repaired, _ = compare_file(ROOT / config["original"]["path"], stop)
    base = rows(config["proposals"])
    for anchor in config["use_anchors"]:
        recent = known[anchor]
        sku = recent["product_id"]
        identity = sha256(f"EGH-SUJ|{sku}".encode()).hexdigest()
        base.append({"id": f"short-source-{identity[:24]}", "product_id": sku, "group_hash": identity,
                     "views": {"bmecat": vars(rich[sku]), "datanorm": vars(original[sku])},
                     "reconstructed_datanorm": vars(repaired[sku]), "independent_label": recent["expected"],
                     "label_reference": anchor})
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    for item in base:
        views = {**item["views"], "datanorm-joined": item["reconstructed_datanorm"]}
        result = {}
        for name, row in views.items():
            if monotonic() >= stop:
                raise TimeoutError("The complete source menu panel did not fit in its bound")
            if row["product_id"] != item["product_id"]:
                raise ValueError("A source view is paired with the wrong original order number")
            menu = candidate_menus(row, menu_views(weighted, row, terms, evidence_terms), lexical, roles,
                                   product_fields)["fused_eight"]
            if "menu" in row and menu != row["menu"]:
                raise ValueError("The original lookup menu differs from its registered view")
            result[name] = {**row, "menu": menu, "format": name}
        yield {"id": item["id"], "group": item["group_hash"], "product_id": item["product_id"], "views": result,
               "independent_label": item.get("independent_label"), "label_reference": item.get("label_reference")}


def freeze(config, catalog):
    proposals = {row["id"]: row for row in rows(config["prepared"])}
    groups = set()
    for registration in config["annotations"]:
        case = proposals[registration["id"]]
        known, disallowed = registration["expected"], set(registration["forbidden_paths"])
        if (not (known or disallowed) or (known and known not in catalog.leaves)
                or any(path not in catalog.leaves for path in disallowed) or known in disallowed):
            raise ValueError("The source constraint contradicts or omits a catalogue reference")
        if case["independent_label"] and case["independent_label"] != known:
            raise ValueError("An existing independent label changed in the format panel")
        cue = literal(registration["cue"])
        if not cue or cue not in literal(case["views"]["bmecat"]["evidence"]) or not registration["rationale"]:
            raise ValueError("The review cue must originate in the exact matched fuller source article")
        if case["group"] in groups:
            raise ValueError("The registered supplier group occurs more than once")
        groups.add(case["group"])
        for name, view in case["views"].items():
            yield {**view, "id": f"{case['id']}-{name}", "group": case["group"], "kind": "abbreviated_source_pair",
                   "fixture_language": view["language"], "expected": known, "forbidden_paths": sorted(disallowed),
                   "source_cue": registration["cue"], "rationale": registration["rationale"],
                   "label_reference": case["label_reference"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    catalog = load_reference("cpu")[2]
    if config["operation"] == "prepare":
        result = list(prepare(config, catalog, stop))
        counts = {"groups": len(result), "source_views": sum(len(row["views"]) for row in result)}
    elif config["operation"] == "freeze":
        result = list(freeze(config, catalog))
        counts = {"groups": len({row["group"] for row in result}), "formats": Counter(row["format"] for row in result),
                  "exact_views": sum(bool(row["expected"]) for row in result)}
    else:
        raise ValueError("Unknown DATANORM source panel operation")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, **counts, "training_eligible": False,
                        "panel": persist(output.with_suffix(".jsonl.gz"), result), "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Recorded source-aligned title variants and their reviewed catalogue constraints",
                   hill_metrics={"original supplier groups": counts["groups"]}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(),"sha256": digest(output)})


if __name__ == "__main__":
    main()
