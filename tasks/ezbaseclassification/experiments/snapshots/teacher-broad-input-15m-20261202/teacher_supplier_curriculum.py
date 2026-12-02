"""Collect catalog-anchored training evidence from bounded supplier export samples."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
from dataclasses import replace
from hashlib import sha256
from itertools import islice
from pathlib import Path
import re
import sys
from time import perf_counter
import unicodedata
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from defusedxml.common import DefusedXmlException
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import Catalog
import runtime


PRODUCT_TASK = ROOT / "tasks/product-classification"
CANDIDATES = PRODUCT_TASK / "experiments/candidates"
runtime.__path__ += [str(CANDIDATES / name) for name in ("archive-tabular", "native-streaming")]

TITLE_FIELDS = {"name", "articlename", "article name", "productname", "description", "omschrijving", "kind"}
ANCHOR_FIELDS = TITLE_FIELDS - {"kind"}
COMPATIBLE = re.compile(r"\b(?:fits|compatible|spare part for|geschikt voor|past op|passend für|geeignet für|adapté à)\b",
                        re.IGNORECASE)


def phrase(text):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def file_key(path):
    repaired = path.translate({code: chr(code - 0xdc00) for code in range(0xdc80, 0xdd00)})
    return unicodedata.normalize("NFC", repaired).casefold()


def records(path, kind):
    import dirty_adapters
    sys.modules.setdefault("runtime.supplier_adapters", dirty_adapters)
    from dirty_adapters import xml_records, xlsx_records, ArticleRecord
    from runtime.supplier_archive import webshop_member
    from runtime.legacy_supplier import legacy_records
    from runtime.tabular_supplier import archived_tabular_records, supplier_columns, tabular_records
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    noop = lambda _: None
    if kind.startswith("WebshopXML"):
        yield from xml_records(path, noop)
    elif kind == "legacy-WebShopXML":
        yield from legacy_records(path)
    elif kind == "ZIP-WebshopXML":
        with webshop_member(path) as payload:
            if payload is None:
                raise ValueError("Unrecognized supplier XML ZIP payload")
            member, locale = payload
            for record in xml_records(member, noop):
                yield replace(record, product=replace(record.product, language=locale)) if locale else record
    elif kind == "ZIP-supplier-TSV":
        yield from archived_tabular_records(path)
    elif kind == "TSV":
        if headers := supplier_columns(path):
            yield from tabular_records(path, headers)
    elif kind == "xlsx":
        yield from xlsx_records(path, noop)
    else:
        metadata = {}
        for article in records_for(path, metadata):
            yield ArticleRecord(article.product_id or article.location, article)


def init(catalog_path, blocked_families, blocked_leaves):
    global CATALOG, CAPTIONS, BLOCKED_FAMILIES, BLOCKED_LEAVES
    CATALOG = Catalog(catalog_path)
    BLOCKED_FAMILIES = blocked_families
    BLOCKED_LEAVES = blocked_leaves
    captions = defaultdict(set)
    for leaf in CATALOG.leaves:
        for locale, value in CATALOG.nodes[leaf].items():
            if words := phrase(value):
                captions[words].add((leaf, locale))
    CAPTIONS = {words: sorted(options) for words, options in captions.items()
                if len({item[0] for item in options}) == 1}


def anchor(evidence, preferred):
    signals = []
    for field in evidence.split(" | "):
        name, sep, value = field.partition(": ")
        name = name.casefold()
        if not sep or name not in TITLE_FIELDS or COMPATIBLE.search(value[:90]):
            continue
        words = phrase(value)[:48]
        if not words:
            continue
        if words in CAPTIONS and (len(words) > 1 or len(words[0]) >= 6):
            signals.append((name, "exact", CAPTIONS[words]))
            continue
        for width in range(min(10, len(words) - 1), 2, -1):
            if words[:width] in CAPTIONS:
                signals.append((name, "prefix", CAPTIONS[words[:width]]))
                break
    if not signals or len({options[0][0] for _, _, options in signals}) != 1:
        return None
    strong = [item for item in signals if item[0] in ANCHOR_FIELDS and item[1] == "exact"]
    if not strong and not (len({item[0] for item in signals}) >= 2
                           and any(item[0] in ANCHOR_FIELDS for item in signals)):
        return None
    leaf, _ = signals[0][2][0]
    locales = {locale for _, _, options in signals for _, locale in options}
    language = next((loc for loc in sorted(locales) if loc.split("-")[0] == preferred.split("-")[0]), None)
    if language is None:
        if len(locales) != 1 or preferred != "und":
            return None
        language = next(iter(locales))
    return leaf, language, "exact supplier field" if strong else "corroborated supplier fields"


def scan(job):
    relative, path, profile, max_rows, per_family, expected_hash = job
    stats = Counter()
    rows, seen, accepted_families = [], set(), Counter()
    if profile["format"] == "PDF catalog":
        return relative, {"gap": "Article boundaries are unverified in the registered profile."}, rows
    try:
        if digest(path) != expected_hash:
            raise ValueError("Supplier export content changed")
        fallback = profile["declared_language"]
        with closing(records(path, profile["format"])) as stream:
            for record in islice(stream, max_rows):
                stats["articles_sampled"] += 1
                product = record.product
                if not product.product_id or product.reason or not product.evidence:
                    stats["missing_identity_or_evidence"] += 1
                    continue
                if record.group in seen:
                    continue
                seen.add(record.group)
                language = product.language
                if language == "und" and fallback in {"nl-NL", "nl", "en", "de", "fr"}:
                    language = fallback
                match = anchor(product.evidence, language)
                if not match:
                    continue
                leaf, language, proof = match
                family = leaf.rsplit("/", 1)[0]
                if family in BLOCKED_FAMILIES or leaf in BLOCKED_LEAVES:
                    stats["protected_anchors"] += 1
                    continue
                if accepted_families[family] >= per_family:
                    continue
                accepted_families[family] += 1
                group = sha256(f"{relative}|{record.group}".encode()).hexdigest()
                rows.append({"id": group, "source": relative, "format": profile["format"],
                             "source_leaf": leaf, "family": family, "language": language,
                             "evidence": product.evidence, "proof": proof})
    except (OSError, ValueError, ParseError, DefusedXmlException, BadZipFile) as error:
        stats["gap"] = type(error).__name__
    return relative, {**stats, "groups_sampled": len(seen), "candidate_groups": len(rows)}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    started = perf_counter()
    profile = read_json(ROOT / config["profile"])
    exclusions = read_json(ROOT / config["exclusions"])
    families, leaves = set(exclusions["family_ids"]), set(exclusions["blocked_leaves"])
    for panel in config["protected_panels"]:
        with (ROOT / panel).open(encoding="utf-8", newline="") as stream:
            families.update(row["expected"].rsplit("/", 1)[0]
                            for row in csv.DictReader(stream, delimiter="\t") if row["expected"])
    by_name = {file_key(path.relative_to(ROOT / config["input_root"]).as_posix()): path
               for path in (ROOT / config["input_root"]).rglob("*") if path.is_file() and not path.is_symlink()}
    profiles = {**profile["source_profile"],
                **{key.removeprefix("DirtyInputData/"): value
                   for key, value in profile["additional_input_profiles"].items()}}
    jobs = [(name, by_name[file_key(name)], entry, config["max_articles_per_source"],
             config["samples_per_source_family"], entry["sha256"])
            for name, entry in sorted(profiles.items()) if file_key(name) in by_name]
    output = ROOT / config["output"]
    rows = []
    stats = {}
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init,
                             initargs=(ROOT / config["catalog"], families, leaves)) as pool:
        for relative, measures, accepted in pool.map(scan, jobs):
            stats[relative] = measures
            rows.extend(accepted)
    write_json(output, {"sources": stats, "candidates": rows, "seconds": perf_counter() - started})
    print(f"Examined {len(stats)} exports and retained {len(rows)} provisional native groups", flush=True)


if __name__ == "__main__":
    main()
