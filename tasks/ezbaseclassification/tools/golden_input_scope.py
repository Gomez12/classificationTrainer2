"""Find evidence-supported category anchors and input shapes in the real supplier inventory."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_inventory import profile_text
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from scale import read_golden
from teacher import CATALOG, FOLDER, INPUT, PROGRESS, RELEASE, TASK, update_current


TITLE_FIELDS = {"name", "naam", "articlename", "article name", "title", "productname", "productnaam",
                "bezeichnung", "designation", "désignation", "artikelnaam"}
DESCRIPTION_FIELDS = {"description", "omschrijving", "description1", "beschreibung"}
COMPATIBILITY = re.compile(r"\b(?:compatible|fits|geschikt voor|past op|geeignet f[uü]r|passt zu|adapt[eé] [àa])\b",
                           re.IGNORECASE)
FORMATS = {
    "xlsx": "supplier-xlsx", "TSV": "supplier-tsv", "ZIP-supplier-TSV": "supplier-zip-tsv",
    "WebshopXML": "webshop-xml", "legacy-WebShopXML": "legacy-xml", "ZIP-WebshopXML": "webshop-zip-xml",
}


class CaptionIndex:
    def __init__(self, catalog):
        index = defaultdict(set)
        for leaf in catalog.leaves:
            for language, value in catalog.nodes[leaf].items():
                words = tuple(folding(value).split())
                if words:
                    index[words].add((leaf, language))
        self.lookup = {words: (next(iter({leaf for leaf, _ in entries})), sorted({lang for _, lang in entries}))
                       for words, entries in index.items() if len({leaf for leaf, _ in entries}) == 1}
        self.widths = sorted({len(words) for words in self.lookup if len(words) > 1}, reverse=True)

    def match(self, evidence):
        titles, descriptions = [], []
        for section in evidence.split(" | "):
            key, _, value = section.partition(": ")
            if key.casefold() in TITLE_FIELDS:
                titles.append(value)
            elif key.casefold() in DESCRIPTION_FIELDS:
                descriptions.append(value)
        for fields in (titles, descriptions[:1]):
            parts = [tuple(folding(COMPATIBILITY.split(field, maxsplit=1)[0]).split())[:56]
                     for field in fields if field]
            matches = [self.lookup[words] for words in parts if words in self.lookup]
            if not matches:
                for size in self.widths:
                    matches = [self.lookup[segment] for words in parts for start in range(len(words) - size + 1)
                               if (segment := words[start:start + size]) in self.lookup]
                    if matches:
                        break
            if matches:
                leaves = {leaf for leaf, _ in matches}
                if len(leaves) == 1:
                    return matches[0][0], {language for _, locales in matches for language in locales}
                return None
        return None


def pool_records(config, progress):
    for path in config["scope_pools"]:
        manifest = read_json(ROOT / path)
        for name, info in manifest["source_inventory"].items():
            if info["sha256"] != progress["input_fingerprints"][f"DirtyInputData/{name}"]:
                raise ValueError(f"Scope evidence belongs to a different supplier export: {name}")
        split = manifest["pools"]["training_pool"]
        archive = ROOT / manifest["storage"] / split["path"]
        if digest(archive) != split["sha256"]:
            raise ValueError("The supplier scope archive has changed")
        checksum = sha256()
        count = 0
        with gzip.open(archive, "rb") as stream:
            for line in stream:
                checksum.update(line)
                row = json.loads(line)
                if row["label_status"] != "unreviewed":
                    raise ValueError("Scope selection expects unreviewed supplier groups")
                if row["source_file"] not in config["full_group_sources"]:
                    yield row["source_file"], row["group_key"], row["article"]
                count += 1
        if count != split["groups"] or checksum.hexdigest() != split["payload_sha256"]:
            raise ValueError("The supplier archive is incomplete")


def full_source_records(path, format_name):
    from runtime.supplier_adapters import records, xml_records
    from runtime.supplier_archive import webshop_member
    from runtime.tabular_supplier import archived_tabular_records

    if format_name == "ZIP-supplier-TSV":
        yield from archived_tabular_records(path)
    elif format_name == "ZIP-WebshopXML":
        with webshop_member(path) as payload:
            if payload is None:
                raise ValueError("Expected a supported ZIP WebshopXML source")
            member, language = payload
            with closing(xml_records(member, lambda _: None)) as articles:
                for article in articles:
                    if language:
                        article = replace(article, product=replace(article.product, language=language))
                    yield article
    else:
        yield from records(path, lambda _: None)


def complete_small_sources(config, progress):
    for name in config["full_group_sources"]:
        path = INPUT / name
        if digest(path) != progress["input_fingerprints"][f"DirtyInputData/{name}"]:
            raise ValueError(f"Supplier export changed: {name}")
        seen = set()
        with closing(full_source_records(path, progress["source_profile"][name]["format"])) as source:
            for record in source:
                if record.group not in seen:
                    seen.add(record.group)
                    yield name, record.group, vars(record.product)


def blocked_families(config, catalog):
    blocked = {row["group"] for row in read_golden(catalog) if row["expected"]}
    for path in config["blocked_family_manifests"]:
        blocked.update(read_json(ROOT / path)["family_ids"])
    for checkpoint in config["checkpoints"]:
        path = ROOT / checkpoint["path"] / "training.json"
        if digest(path) != checkpoint["files"]["training.json"]:
            raise ValueError("The retained adapter exposure ledger differs")
        blocked.update(row.get("group") or row["family"] for row in read_json(path)["events"])
    return blocked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    started = monotonic()
    catalog = Catalog(CATALOG)
    index = CaptionIndex(catalog)
    blocked = blocked_families(config, catalog)
    profiles = defaultdict(Counter)
    anchors = defaultdict(Counter)
    source_lengths = defaultdict(Counter)
    source_languages = defaultdict(Counter)
    seen = set()
    last = monotonic()
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, key, article in stream:
            token = (source, key)
            if token in seen:
                raise ValueError("Repeated source group in the scope inventory")
            seen.add(token)
            profile = profiles[source]
            profile["observed_groups"] += 1
            if article["reason"] or not article["product_id"]:
                profile["input_errors"] += 1
                continue
            _, length = profile_text(article["evidence"])
            source_lengths[source][length] += 1
            tag = article["language"].split("-")[0]
            source_languages[source][tag] += 1
            match = index.match(article["evidence"])
            if match:
                leaf, languages = match
                profile["anchored_groups"] += 1
                if leaf.rpartition("/")[0] in blocked:
                    profile["excluded_family_groups"] += 1
                else:
                    available = {lang.split("-")[0]: lang for lang in catalog.nodes[leaf]}
                    declared = progress["source_profile"][source]["declared_language"].split("-")[0]
                    locale = available.get(tag) or available.get(declared)
                    if not locale and len(languages) == 1:
                        locale = next(iter(languages))
                    if locale:
                        anchors[(source, leaf, locale)][length] += 1
                        profile["usable_anchor_groups"] += 1
                    else:
                        profile["ambiguous_locale_groups"] += 1
            if monotonic() - last > 12:
                last = monotonic()
                update_current(phase=f"Checked {len(seen):,} real supplier groups for catalog scope",
                               breadth_profile={"supplier groups inspected": len(seen), "matched scope anchors": len(anchors)})
    labeled = [{"source": source, "leaf": leaf, "locale": locale,
                "format": FORMATS[progress["source_profile"][source]["format"]],
                "group_count": sum(lengths.values()), "lengths": lengths}
               for (source, leaf, locale), lengths in sorted(anchors.items())]
    report = {"records": len(seen), "source_profiles": profiles, "evidence_lengths": source_lengths,
              "observed_language_tags": source_languages, "anchors": labeled,
              "blocked_families": sorted(blocked), "eligible_families": len({r["leaf"].rpartition("/")[0] for r in labeled}),
              "eligible_leaves": len({r["leaf"] for r in labeled}), "seconds": monotonic() - started,
              "method": "Unique official captions in product titles or leading descriptions, excluding compatibility text. "
                        "Export category hints are ignored. Only aggregate category scope is retained."}
    receipt = FOLDER / "supplier-golden-scope.json"
    write_json(receipt, report)
    update_current(phase="Saved supported source, format, language and catalog scope",
                   breadth_profile={"supplier groups inspected": len(seen),
                                    "anchored source groups": sum(row["usable_anchor_groups"] for row in profiles.values()),
                                    "independent in-scope families": report["eligible_families"],
                                    "in-scope catalog leaves": report["eligible_leaves"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
