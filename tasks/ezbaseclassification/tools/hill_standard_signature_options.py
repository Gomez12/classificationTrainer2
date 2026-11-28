"""Compare explicit standard-form and material qualifiers against current catalog options."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


STANDARD = re.compile(r"(?<!\w)(?:din\s+en\s+iso|din\s+iso|en\s+iso|din|iso)\s+"
                      r"(?P<number>\d+)(?P<part>-\d+)?(?P<form>[a-z])?(?![\w-])", re.I)
TYPED_FORM = re.compile(r"\b(?:form|forme|vorm|type)\s+([abc])\b", re.I)
SOLD_FIELDS = {"name", "naam", "artikelname", "nom", "titel", "title", "product",
               "productnaam", "désignation", "bezeichnung", "benaming"}
QUALIFIED_FIELDS = {"material", "materiaal", "matière", "werkstoff", "finish", "oberfläche",
                    "afwerking", "finition", "coating"}
CITATION_FIELDS = {"standard", "norm", "norme", "normering"}
REFERENCE_MARKERS = re.compile(r"\b(?:geeignet für|passend für|suitable for|compatible with|"
                               r"for use with|geschikt voor|passend op|adapté à)\b", re.I)
QUALIFIERS = (
    ("zinc black", r"schwarz verzinkt|zinc[ -]plated black|zwart verzinkt|zingué noir"),
    ("zinc yellow", r"gelb verzinkt|yellow zinc plat(?:ed|ing)|zinc[ -]plated yellow|geel verzinkt|zingué jaune"),
    ("zinc hot dip", r"feuerverzinkt|hot[ -]dip(?: zinc)?(?: galvaniz\w+| zinc plated)?|"
                      r"thermisch verzinkt|verzinkt door onderdompeling|galvanisé à chaud"),
    ("zinc plain", r"galvanisch verzinkt|elektrolytisch verzinkt|elektroverzinkt|"
                    r"verzinkt|zinc[ -]plat(?:ed|ing)|galvanis(?:ed|é)|zingué"),
    ("stainless", r"edelstahl|rostfrei|stainless steel|roestvast staal|rvs|inox|acier inoxydable|a[24]"),
    ("aluminium", r"alu(?:minium)?|aluminum"),
    ("copper", r"kupfer|koper|copper|cuivre"),
    ("brass", r"messing|brass|laiton"),
    ("polyamide", r"polyamid(?:e)?|nylon"),
    ("steel", r"stahl|steel|staal|acier"),
)
FEATURES = tuple((name, re.compile(rf"(?<!\w)(?:{values})(?!\w)", re.I))
                 for name, values in QUALIFIERS)
FORMS = {"125": {"-1"}}


def variants(text):
    remaining = text
    values = set()
    for name, pattern in FEATURES:
        if pattern.search(remaining):
            values.add(name)
            remaining = pattern.sub(" ", remaining)
    if values - {"steel"}:
        values.discard("steel")
    if values - {"zinc plain"}:
        values.discard("zinc plain")
    return values


def codes(text):
    forms = set(TYPED_FORM.findall(text))
    form_from_text = next(iter(forms)) if len(forms) == 1 else ""
    result = set()
    for match in STANDARD.finditer(text):
        prefix = "iso" if "iso" in match[0] else "din"
        number, part, form = match["number"], match["part"] or "", match["form"] or ""
        if prefix == "din" and form_from_text and part in FORMS.get(number, ()):
            result.add((prefix, number, "", form_from_text))
        else:
            result.add((prefix, number, part, form))
    return result


def evidence_signatures(evidence):
    names, properties, standards = [], [], []
    for chunk in literal(evidence).split(" | "):
        key, separator, value = chunk.partition(": ")
        if not separator or not value or REFERENCE_MARKERS.search(value):
            continue
        if key in SOLD_FIELDS:
            names.append(value)
        elif key in QUALIFIED_FIELDS:
            properties.append(value)
        elif key in CITATION_FIELDS and STANDARD.search(value):
            standards.append(value)
    if len(names) != 1:
        return set(), set()
    title = names[0]
    from_name = codes(title)
    from_fields = set().union(*(codes(field) for field in standards))
    if from_name and from_fields and from_name.isdisjoint(from_fields):
        return set(), set()
    return from_name | from_fields, variants(" ".join([title, *properties]))


def catalog_signatures(catalog):
    by_standard = defaultdict(dict)
    for path in catalog.leaves:
        captions = {locale: literal(catalog.labels(path, locale)[-1] or "") for locale in catalog.languages}
        references = set().union(*(codes(caption) for caption in captions.values()))
        # The catalog can translate an exact German surface qualifier as simply "coated".
        # Prefer German when that caption supplies an explicit physical variant.
        reading = next((values for caption in captions.values() if (values := variants(caption))), set())
        german = variants(captions["de"])
        if german:
            reading = german
        for standard in references:
            by_standard[standard][path] = reading
    return by_standard


def qualified_options(evidence, index):
    references, properties = evidence_signatures(evidence)
    if len(properties) != 1 or not references:
        return ()
    choices = {path for reference in references for path, supply in index[reference].items()
               if supply == properties}
    return tuple(choices) if len(choices) == 1 else ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    index = catalog_signatures(catalog)
    panels, results = {}, []
    for name, panel in config["panels"].items():
        stats = Counter()
        for row in normalized_rows(panel):
            menu, expected = row["menu"], row["expected"]
            qualified = qualified_options(row["evidence"], index)
            added = tuple(path for path in qualified if path not in menu)
            candidate = merge_menu(menu[:7], added[:1], menu) if added else menu
            stats.update({"records": 1, "eligible": bool(expected), "reference_exact_offered": expected in menu,
                          "candidate_exact_offered": expected in candidate, "qualified_matches": bool(qualified),
                          "changed_menu": candidate != menu, "changed_review_control": not expected and candidate != menu,
                          "new_exact": expected in candidate and expected not in menu,
                          "lost_exact": expected in menu and expected not in candidate})
            results.append({**row, "panel": name, "candidate_menu": candidate, "qualified_options": qualified})
        panels[name] = stats
    output = FOLDER / f"{config['id']}.json"
    trace = persist(output.with_suffix(".jsonl.gz"), results)
    receipt = {"panel": trace, "metrics": panels, "catalog": catalog.version, "standards_indexed": len(index),
               "new_model_forwards": 0, "seconds": monotonic() - started}
    write_json(output, receipt)
    update_current(phase=f"Compared literal standard forms and physical qualifiers on {len(results)} product views",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   hill_metrics={key: stats["candidate_exact_offered"] for key, stats in panels.items()}, device="cpu")


if __name__ == "__main__":
    main()
