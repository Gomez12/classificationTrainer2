"""Freeze independent Golden Synthetic BMEcat and DATANORM physical fixtures."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter
from xml.etree import ElementTree as ET

from breadth_datasets import make_exact, make_review
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for
from teacher_context_prior import verify
from teacher_wide_breadth_dataset import balanced, unique_paths
from teacher_wide_numeric import Catalog, WIDTH, add_reserves
from teacher_wide_retrieval import candidate_policies


def variants(catalog, pool, kind, groups, unique, settings):
    rows = []
    for family in balanced(pool, settings["seed"]):
        index = len(rows)
        if index == settings["positives"] + settings["controls"]:
            break
        locale = ("de", "en", "nl-NL")[index % 3] if kind == "bmecat" else "de"
        leaves = sorted(path for path in groups[family] if path in unique[locale])
        wants_review = index >= settings["positives"]
        if len(leaves) < (2 if wants_review else 1):
            continue
        rng = Random(f"{settings['seed']}|{family}")
        leaf = rng.choice(leaves)
        other = next((item for item in leaves if item != leaf), None)
        sample = (make_review(catalog, family, (leaf, other), locale, index, index) if wants_review
                  else make_exact(catalog, leaf, locale, index, index, other))
        fields = sample["input"]
        title = fields["name"]
        body = " | ".join([fields["description"], *(f"{key}: {value}" for key,value in fields["attributes"].items())])
        if kind == "datanorm":
            try:
                (title+body).encode("cp850")
            except UnicodeEncodeError:
                continue
            if ";" in title or ";" in body:
                continue
        rows.append({"id":f"scale-{kind}-{index+1:03d}","title":title,"description":body,
                     "family":family,"expected":sample["expected"] or "",
                     "language":locale,"format":"BMEcat XML" if kind=="bmecat" else "DATANORM",
                     "rationale":sample["rationale"]})
    if len(rows) != settings["positives"] + settings["controls"]:
        raise ValueError(f"Too few physically representable {kind} cases")
    return rows


def serialize(path, rows, kind):
    if kind == "bmecat":
        root = ET.Element("BMECAT", {"version":"2005"})
        records = ET.SubElement(root, "T_NEW_CATALOG")
        for row in rows:
            item = ET.SubElement(records, "PRODUCT")
            ET.SubElement(item, "SUPPLIER_PID").text = row["id"]
            details = ET.SubElement(item, "PRODUCT_DETAILS")
            locale = row["language"].split("-")[0]
            ET.SubElement(details, "DESCRIPTION_SHORT", {"lang":locale}).text = row["title"]
            ET.SubElement(details, "DESCRIPTION_LONG", {"lang":locale}).text = row["description"]
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    else:
        lines = ["V  Synthetic  EZ-base breadth fixtures"]
        lines.extend(f"A;N;{row['id']};;{row['title']};{row['description']}" for row in rows)
        path.write_text("\n".join(lines)+"\n", encoding="cp850")


def freeze(config):
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT/config["catalog"])
    plan = read_json(ROOT/config["split_plan"])
    held = set(plan["fresh_evaluation_pool"])
    for path in config["prior_panels"]:
        held.difference_update(row["family"] for row in read_json(ROOT/path))
    if held.intersection(plan["training_families"]):
        raise ValueError("Fixture family appears in training")
    families = defaultdict(list)
    universe = sorted(catalog.leaves)
    for path in universe:
        family = path.rsplit("/",1)[0]
        if family in held:
            families[family].append(path)
    searchable = ProductSearch(catalog)
    unique = unique_paths(catalog)
    folder = ROOT / config["directory"]
    final, fixtures = [], []
    for kind, settings in config["formats"].items():
        candidates = variants(catalog, held, kind, families, unique, settings)
        physical = folder / ("source-bmecat.xml" if kind=="bmecat" else "source-datanorm.001")
        serialize(physical, candidates, kind)
        parsed = {row.product_id:row for row in records_for(physical,{})}
        if set(parsed) != {row["id"] for row in candidates}:
            raise ValueError("A physical source missed a product")
        for item in candidates:
            article = parsed[item["id"]]
            if (article.reason or not article.evidence
                    or article.language.split("-")[0]!=item["language"].split("-")[0]):
                raise ValueError("The production source reader lost evidence or language")
            if item["expected"]:
                caption = catalog.nodes[item["expected"]][item["language"]].casefold()
                if caption not in article.evidence.casefold():
                    raise ValueError("Catalog evidence was dropped in the physical round trip")
            item["evidence"] = article.evidence
            lexical = [path for path, _ in searchable.retrieve(article.evidence, WIDTH, item["language"])]
            item["paths"] = add_reserves(lexical, universe, Random(item["id"]))
            item["paths"] = candidate_policies(item, catalog, searchable, settings["seed"])["protected_fusion"]
            held.remove(item["family"])
            item.pop("description")
            final.append(item)
        fixtures.append({"path":physical.relative_to(ROOT).as_posix(),"sha256":digest(physical),"records":len(candidates)})
    path=folder/"board.json"
    write_json(path,final)
    count=sum(bool(row["expected"]) for row in final)
    write_json(folder/"manifest.json",{"path":path.relative_to(ROOT).as_posix(),"sha256":digest(path),
        "cases":len(final),"families":len({row["family"] for row in final}),
        "eligible":count,"controls":len(final)-count,"training_eligible":False,
        "scope":"Independent Golden Synthetic records physically parsed by BMEcat or DATANORM supplier adapters.",
        "candidate_available":sum(bool(row["expected"] and row["expected"] in row["paths"]) for row in final),
        "branches":len({row["family"].split("/")[0] for row in final}),"formats":Counter(row["format"] for row in final),
        "languages":Counter(row["language"] for row in final),"fixtures":fixtures,"seconds":perf_counter()-started})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    freeze(read_json(parser.parse_args().config))


if __name__=="__main__":
    main()
