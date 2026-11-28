"""Freeze catalog-verified articles in the formats observed in downloaded exports."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import chain
from pathlib import Path
import sys
from time import monotonic
from xml.etree.ElementTree import Element, ElementTree, SubElement

from breadth_datasets import WORDS, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


EXTERNAL_GROUP = "SYNTHETIC-FOREIGN-CLASS"
SERIAL_FORMATS = ("bmecat-1.2", "bmecat-2005", "manufacturer-csv", "price-workbook", "datanorm-4")
SOURCE_LANGUAGE_CODES = {"nl-NL": "dut", "de": "deu", "en": "eng", "fr": "fra"}


def feasible(value, format_name):
    if not value or value.startswith("=") or " | " in value:
        return False
    if format_name == "datanorm-4":
        return len(value) <= 40 and ";" not in value and value.encode("cp850", errors="ignore").decode("cp850") == value
    if format_name == "manufacturer-csv":
        return len(value) <= 160 and value.encode("cp1252", errors="ignore").decode("cp1252") == value
    return len(value) <= 160


def inventory(catalog):
    groups = defaultdict(list)
    captions = Counter()
    for path in catalog.leaves:
        groups[path.rpartition("/")[0]].append(path)
        captions.update((locale, literal(catalog.nodes[path].get(locale, ""))) for locale in WORDS)
    return groups, captions


def fixtures(catalog, available, captions, occupied, split, config):
    result = []
    branches = Counter()
    for (format_name, locale, exact_count, review_count) in config["layout_quotas"][split]:
        if format_name not in SERIAL_FORMATS or (format_name == "datanorm-4" and locale != "de"):
            raise ValueError("Unexpected downloaded layout and language combination")
        eligible = {}
        for group, leaves in available.items():
            if group in occupied:
                continue
            local = [(leaf, catalog.labels(leaf, locale)[-1]) for leaf in leaves]
            usable = [(leaf, caption) for leaf, caption in local
                      if feasible(caption, format_name) and captions[locale, literal(caption)] == 1]
            if usable:
                eligible[group] = usable
        for position in range(exact_count + review_count):
            exact = position < exact_count
            empty = not exact and (format_name == "datanorm-4" or position % 2 == 0)
            choices = (group for group, offers in eligible.items() if exact or empty or len(offers) >= 2)
            group = min(choices, key=lambda key: (branches[key.split("/")[0]],
                        order(config["seed"], f"{split}|{format_name}|{locale}|{position}|{key}")), default=None)
            if group is None:
                raise ValueError("The protected pool cannot meet the downloaded-layout group quotas")
            paths = eligible.pop(group)
            occupied.add(group)
            branches[group.split("/")[0]] += 1
            paths.sort(key=lambda item: order(config["seed"], f"{split}|{position}|{item[0]}"))
            leaf, name = paths[0]
            group_caption = catalog.labels(leaf, locale)[-2]
            detail = group_caption if feasible(group_caption, format_name) else WORDS[locale][4]
            possible = []
            if empty:
                name = detail = ""
            elif not exact:
                possible = [item[0] for item in paths[:2]]
                name = WORDS[locale][6]
                detail = f"{WORDS[locale][7]} {paths[0][1]}; {paths[1][1]}."
            identity = f"layout-{split}-{len(result) + 1:04}"
            result.append({"id": identity, "group": group, "format": format_name, "fixture_language": locale,
                           "name": name, "description": detail, "expected": leaf if exact else None,
                           "scope_evidence": "catalog supported" if exact else "identifier only" if empty
                           else "ordered variant absent", "possible_leaves": possible})
    return result


def bmecat(path, rows, locale, modern):
    attributes = {"version": "2005" if modern else "1.2"}
    if modern:
        attributes["xmlns"] = "http://www.bmecat.org/bmecat/2005"
    root = Element("BMECAT", attributes)
    header = SubElement(root, "HEADER")
    SubElement(SubElement(header, "CATALOG"), "LANGUAGE").text = locale
    SubElement(SubElement(header, "SUPPLIER"), "SUPPLIER_NAME").text = "Synthetic manufacturer"
    body = SubElement(root, "T_NEW_CATALOG")
    tag = "PRODUCT" if modern else "ARTICLE"
    for row in rows:
        article = SubElement(body, tag)
        SubElement(article, "SUPPLIER_PID" if modern else "SUPPLIER_AID").text = row["id"]
        details = SubElement(article, tag + "_DETAILS")
        SubElement(details, "DESCRIPTION_SHORT", {"lang": locale}).text = row["name"]
        SubElement(details, "DESCRIPTION_LONG", {"lang": locale}).text = row["description"]
        features = SubElement(article, tag + "_FEATURES")
        SubElement(features, "REFERENCE_FEATURE_GROUP_ID").text = EXTERNAL_GROUP
    ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def export(path, rows, format_name, locale):
    if format_name.startswith("bmecat"):
        bmecat(path, rows, locale, format_name == "bmecat-2005")
        return
    fields = [("Artikelnummer", "Productnaam", "DescriptionLong", "Product classification")]
    fields.extend((row["id"], row["name"], row["description"], EXTERNAL_GROUP) for row in rows)
    if format_name == "manufacturer-csv":
        with path.open("w", encoding="cp1252", newline="") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow((*fields[0], "Währung"))
            writer.writerows((*record, "EUR") for record in fields[1:])
    elif format_name == "price-workbook":
        from openpyxl import Workbook

        workbook = Workbook()
        for record in fields:
            workbook.active.append(record)
        workbook.save(path)
        workbook.close()
    else:
        with path.open("w", encoding="cp850", newline="") as stream:
            stream.write("V synthetic catalog export\r\n")
            for row in rows:
                stream.write(f"A;N;{row['id']};00;{row['name']};{row['description']};1;0;ST;0;;;\r\n")
                stream.write(f"B;N;{row['id']};{row['id']};;;;;;;;;;;\r\n")


def observations(rows, folder, catalog, reader, options):
    suffixes = dict(zip(SERIAL_FORMATS, (".xml", ".xml", ".csv", ".xlsx", ".001"), strict=True))
    layouts = defaultdict(list)
    for row in rows:
        layouts[row["format"], row["fixture_language"]].append(row)
    for (format_name, locale), fixtures_for_file in layouts.items():
        path = folder / f"{format_name}_{SOURCE_LANGUAGE_CODES[locale]}_sample{suffixes[format_name]}"
        export(path, fixtures_for_file, format_name, locale)
        source_sha256 = digest(path)
        expected = {row["id"]: row for row in fixtures_for_file}
        for article in reader(path, {}):
            row = expected.pop(article.product_id, None)
            if row is None or article.reason or EXTERNAL_GROUP in article.evidence:
                raise ValueError("Unexpected or repeated decoded ID, or a foreign classification leaked into evidence")
            text = literal(article.evidence)
            if any(literal(cue) not in text for cue in (row["name"], row["description"])):
                raise ValueError(f"The supplier adapter lost a verified product phrase in {row['id']}")
            if row["scope_evidence"] == "identifier only" and text:
                raise ValueError("Identifier-only fixture has invented product evidence")
            menu = options(article) if text else []
            if len(menu) != len(set(menu)) or len(menu) > 8 or any(path not in catalog.nodes for path in menu):
                raise ValueError("Unsupported catalog options from native synthetic evidence")
            yield {**row, "source": path.name, "source_location": article.location, "source_sha256": source_sha256,
                   "evidence": article.evidence, "language": article.language, "menu": menu,
                   "kind": "exact" if row["expected"] else "review"}
        if expected:
            raise ValueError("A generated article was lost by the supplier adapter")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    catalog = Catalog(ROOT / config["current_catalog"])
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def options(article):
        row = {"evidence": article.evidence, "language": article.language}
        return candidate_menus(row, menu_views(weighted, row, terms, evidence_terms), lexical, roles,
                               product_fields)["fused_eight"]

    checkpoint = verify_checkpoint(config["adapter"])
    fitted = {event["group"] for event in read_json(checkpoint / "training.json")["events"]}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    occupied = set()
    for row in chain.from_iterable(normalized_rows(panel) for panel in config["exclude_panels"]):
        occupied.add(row["group"])
        if contrast := row.get("contrast_group"):
            occupied.add(contrast)
    groups, captions = inventory(catalog)
    available = {group: leaves for group, leaves in groups.items() if group in protected - fitted}
    panels = {}
    for split in config["layout_quotas"]:
        planned = fixtures(catalog, available, captions, occupied, split, config)
        folder = FOLDER / f"{config['id']}-{split}-fixtures"
        folder.mkdir()
        rows = list(observations(planned, folder, catalog, records_for, options))
        verify_panel_exposure({row["id"]: row for row in rows}, checkpoint)
        metrics = defaultdict(Counter)
        for row in rows:
            counters = metrics[row["format"]]
            counters["cases"] += 1
            counters[row["scope_evidence"]] += 1
            counters["exact choice offered"] += bool(row["expected"] and row["expected"] in row["menu"])
            counters["same input language family"] += row["language"].split("-")[0] == row["fixture_language"].split("-")[0]
        paths = [{"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)} for path in sorted(folder.iterdir())]
        panels[split] = {"panel": persist(FOLDER / f"{config['id']}-{split}.jsonl.gz", rows),
                         "source_files": paths, "formats": metrics, "training_eligible": False}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panels": panels, "seconds": monotonic() - started})
    update_current(phase=f"Round-tripped {sum(p['panel']['records'] for p in panels.values())} protected downloaded-layout cases",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
