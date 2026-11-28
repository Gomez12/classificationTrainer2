"""Check review when a sold standard form is explicit but its distinct variant is absent."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_typed_standard_options import CAPTION_STANDARD
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


DIMENSIONS = re.compile(r"\bm\s*\d+(?:[,.]\d+)?\s*[x×]\s*\d+(?:[,.]\d+)?\s*(?:mm)?\b|\bdn\s+\d+\b", re.IGNORECASE)
PACK = re.compile(r"\bpackeinheit\s+\d+\s+st(?:ü|ue)ck\b", re.IGNORECASE)


def form(value):
    text = PACK.sub(" ", DIMENSIONS.sub(" ", literal(value)))
    return " ".join(word for word in re.findall(r"[\w°-]+", text) if word != "mit")


def standard_forms(catalog):
    forms = defaultdict(lambda: defaultdict(dict))
    for path in catalog.leaves:
        caption = catalog.labels(path, "de")[-1] or ""
        codes = list(CAPTION_STANDARD.finditer(caption))
        if len(codes) != 1:
            continue
        code, = codes
        suffix = caption[code.end():].strip(" ,")
        if suffix.startswith("/"):
            continue
        base = form(caption[:code.end()])
        forms[base][path.rpartition("/")[0]][path] = suffix
    return forms


def undisclosed_standard_variant(evidence, menu, locale, options):
    if locale != "de":
        return ()
    views = {}
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if not separator or key not in {"Name", "Description", "Brand"} or key in views or not value:
            return ()
        views[key] = value
    if "Name" not in views:
        return ()
    views.pop("Brand", None)
    products = {form(value) for value in views.values()}
    exact = products & options.keys()
    if len(exact) != 1:
        return ()
    base, = exact
    code = CAPTION_STANDARD.search(base)
    if code is None or products - {base, base[:code.start()].rstrip()}:
        return ()
    families = options[base]
    if len(families) != 1:
        return ()
    variants, = families.values()
    if not all(variants.values()):
        return ()
    offered = set(menu) & variants.keys()
    if len({literal(variants[path]) for path in offered}) >= 2:
        return tuple(sorted(offered))
    return ()


def freeze(config, catalog, options, valid):
    rows, groups = [], set()
    for family in config["families"]:
        title, chosen = family["title"], family["chosen"]
        group = chosen.rpartition("/")[0]
        variants = family["options"]
        forms = options.get(form(title), {}).get(group, {})
        if group in groups or not set(variants) <= forms.keys() or chosen not in variants:
            raise ValueError("The reviewed fastener evidence differs from the current standard or family")
        groups.add(group)
        if any(path not in valid or path.rpartition("/")[0] != group for path in variants):
            raise ValueError("A standard option is outside its independently verified family")
        expected_review = family["bare_requires_review"]
        if not expected_review and forms[chosen]:
            raise ValueError("A generic standard control must have a fully matching generic path")
        section = group.rpartition("/")[0]
        nearby = [path for path in sorted(valid) if path.startswith(section + "/") and path not in variants and
                  path.rpartition("/")[0] != group]
        marks = [*variants, *nearby[:8 - len(variants)]]
        family_name = catalog.labels(chosen, "de")[-2]
        for mode, expected in (("standard or generic", None if expected_review else chosen),
                               ("explicit variant", variants[-1])):
            ordered = title if mode == "standard or generic" else catalog.labels(expected, "de")[-1]
            evidence = f"Name: {ordered} | Description: {ordered} {family['size']}"
            position = len(rows) % len(marks)
            menu = [*marks[position:], *marks[:position]]
            if bool(undisclosed_standard_variant(evidence, menu, "de", options)) != (expected is None):
                raise ValueError(f"Evidence grade or generic option could not be verified for {family_name}")
            rows.append({"id": f"standard-variant-{len(rows)+1:03}", "group": group, "expected": expected,
                         "language": "de", "fixture_language": "de", "format": "synthetic German supplier evidence",
                         "kind": "exact" if expected else "review", "scope_evidence": mode, "evidence": evidence,
                         "menu": menu, "family_caption": family_name})
    verify_panel_exposure({row["id"]: row for row in rows}, verify_checkpoint(config["adapter"]))
    return rows, groups


def replay(cohort, options):
    cases = {row["id"]: row for row in normalized_rows(cohort["panel"])}
    pairs, examples, seen = [], [], set()
    matches = 0
    for item in source_rows(cohort["trace"]):
        arm = cohort.get("arm", "reference")
        before = item[arm]
        case = cases[before["id"]]
        text = case[cohort.get("evidence_field", "evidence")]
        recorded = item.get("challenger_evidence", item["evidence"]) if arm == "candidate" else item["evidence"]
        if (recorded != text or before["menu"] != case[cohort.get("menu_field", "menu")] or before["id"] in seen or
                any(before[field] != case[field] for field in ("group", "expected", "language", "format"))):
            raise ValueError("A recorded outcome does not match the current standard evidence")
        seen.add(before["id"])
        relevant = undisclosed_standard_variant(text, before["menu"], item["choice_locale"], options)
        matches += bool(relevant)
        after = {**before, "prediction": None} if relevant else before
        if after["prediction"] != before["prediction"]:
            examples.append({"id": case["id"], "expected": case["expected"], "evidence": text,
                             "previous": before["prediction"], "offered_variants": relevant})
        pairs.append((before, after))
    if seen != cases.keys():
        raise ValueError("Some assessed variant cases have no matched model outcome")
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs), "matched_standard_frames": matches, "changes": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    options = standard_forms(catalog)
    report = FOLDER / f"{config['id']}.json"
    if config["operation"] == "freeze":
        rows, groups = freeze(config, catalog, options, set(catalog.leaves))
        result = {"panel": persist(report.with_suffix(".jsonl.gz"), rows), "groups": len(groups),
                  "kinds": Counter(case["kind"] for case in rows), "training_eligible": False}
    else:
        result = {"cohorts": {name: replay(value, options) for name, value in config["cohorts"].items()},
                  "new_model_forwards": 0}
    write_json(report, {**result, "catalog": catalog.version, "seconds": monotonic() - started})
    update_current(phase="Checked supplied standard form and unresolved variant evidence", device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
