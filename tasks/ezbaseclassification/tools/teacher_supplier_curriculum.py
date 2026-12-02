"""Collect catalog-anchored training evidence from bounded supplier export samples."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from defusedxml.ElementTree import iterparse
from defusedxml.common import DefusedXmlException
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import Catalog
import runtime


PRODUCT_TASK = ROOT / "tasks/product-classification"
CANDIDATES = PRODUCT_TASK / "experiments/candidates"
runtime.__path__ += [str(CANDIDATES / name) for name in ("archive-tabular", "native-streaming")]
import dirty_adapters
sys.modules.setdefault("runtime.supplier_adapters", dirty_adapters)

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
    global BY_NUMBER
    BY_NUMBER = {leaf.rsplit("/", 1)[1]: leaf for leaf in CATALOG.leaves}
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


def annotated_groups(source, max_groups):
    """Read current group annotations separately from product evidence."""
    from dirty_adapters import local_name

    result = {}
    stack = []
    group = None
    labels = set()
    groups = 0
    with source.open("rb") as stream:
        for event, node in iterparse(stream, events=("start", "end"), forbid_dtd=True, forbid_external=True):
            tag = local_name(node)
            if event == "start":
                stack.append(node)
                if len(stack) > 96:
                    raise ValueError("Supplier annotation nesting exceeds the supported depth")
                if len(stack) == 3 and tag == "ArticleGroup":
                    groups += 1
                    group = node.get("id") or f"group:{groups}"
                    labels = set()
                continue
            if group is not None:
                if len(stack) == 5 and tag == "Classification" and local_name(stack[-2]) == "Classifications":
                    leaf = BY_NUMBER.get(node.get("id"))
                    label = node.get("name")
                    if leaf and label and any(phrase(label) == phrase(value) for value in CATALOG.nodes[leaf].values()):
                        labels.add(leaf)
                if len(stack) == 3 and tag == "ArticleGroup":
                    if len(labels) == 1:
                        result[group] = next(iter(labels))
                    group = None
                    if groups >= max_groups:
                        break
            stack.pop()
            if stack:
                stack[-1].remove(node)
            node.clear()
    return result


def annotations(path, kind, limit):
    if kind.startswith("WebshopXML"):
        return annotated_groups(path, limit)
    if kind == "ZIP-WebshopXML":
        from runtime.supplier_archive import webshop_member

        with webshop_member(path) as payload:
            if payload is not None:
                return annotated_groups(payload[0], limit)
    return {}


def supported_annotation(evidence, preferred, leaf, qualified=False):
    """Require independent sold-title evidence for the complete annotated caption."""
    languages = [loc for loc in CATALOG.languages if loc.split("-")[0] == preferred.split("-")[0]]
    if preferred == "und":
        languages = CATALOG.languages
    fields, details = [], []
    for section in evidence.split(" | "):
        key, sep, value = section.partition(": ")
        if sep and key.casefold() in ANCHOR_FIELDS and not COMPATIBLE.search(value[:100]):
            fields.append(phrase(value)[:64])
        elif (qualified and sep and (key.casefold().startswith("specification") or key.casefold() in
              {"material", "materiaal", "werkstoff", "matériau", "standard", "norm", "norme",
               "type", "kwaliteit", "quality", "finish", "surface", "afwerking"})):
            details.append(phrase(value)[:30])
    if not fields:
        return None
    for locale in languages:
        expected = phrase(CATALOG.nodes[leaf][locale])
        if len(expected) < 2:
            continue
        # Require the type at the start or complete official caption as a contiguous
        # phrase. Category, brand, compatibility, and embedded labels are excluded.
        ordered = any(any(words[index:index + len(expected)] == expected
                          for index in range(min(3, len(words) - len(expected) + 1))) for words in fields)
        type_with_attributes = (len(expected) >= 3 and any(words[:1] == expected[:1] for words in fields)
                                and set(expected).issubset({word for words in fields for word in words}))
        if ordered or type_with_attributes:
            return leaf, locale, "current catalog annotation with independent title evidence"
        if qualified and len(expected) >= 3:
            ignored = {"de", "du", "des", "en", "avec", "pour", "und", "mit", "aus", "für", "met",
                       "van", "voor", "and", "with", "for", "in"}
            significant = [word for word in expected if word not in ignored]
            subject = tuple(significant[:2])
            title_support = any(words[index:index + 2] == subject
                                for words in fields for index in range(min(3, len(words) - 1)))
            qualifiers = {word for words in details for word in words}
            supplied = {word for words in [*fields, *details] for word in words}
            if (len(significant) > 2 and title_support and set(significant).issubset(supplied)
                    and qualifiers.intersection(significant[2:])
                    and not supplied.intersection({"without", "sans", "ohne", "zonder"})):
                return leaf, locale, "current catalog annotation with sold title and explicit qualifiers"
    return None


def scan(job):
    relative, path, profile, max_rows, per_family, expected_hash, use_annotations, use_qualifiers, annotation_cap = job
    stats = Counter()
    rows, seen, accepted_families = [], set(), Counter()
    if profile["format"] == "PDF catalog":
        return relative, {"gap": "Article boundaries are unverified in the registered profile."}, rows
    try:
        if digest(path) != expected_hash:
            raise ValueError("Supplier export content changed")
        fallback = profile["declared_language"]
        labels = annotations(path, profile["format"], min(max_rows, annotation_cap)) if use_annotations else {}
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
                supplied = labels.get(record.group)
                if supplied is not None and match and match[0] != supplied:
                    stats["conflicting_supplier_anchors"] += 1
                    continue
                if not match and supplied is not None:
                    match = supported_annotation(product.evidence, language, supplied, use_qualifiers)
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
    jobs = [(name, by_name[file_key(name)], entry,
             config.get("article_caps", {}).get(name, config["max_articles_per_source"]),
             config["samples_per_source_family"], entry["sha256"], config.get("use_annotations", False), config.get("use_qualifiers", False),
             config.get("annotation_cap", 18000))
            for name, entry in sorted(profiles.items()) if file_key(name) in by_name
            and (not config.get("only_sources") or name in config["only_sources"])]
    missing = [name for name in profiles if file_key(name) not in by_name]
    output = ROOT / config["output"]
    rows = []
    stats = {}
    with ProcessPoolExecutor(max_workers=config["workers"], initializer=init,
                             initargs=(ROOT / config["catalog"], families, leaves)) as pool:
        pending = [pool.submit(scan, job) for job in jobs]
        for future in as_completed(pending):
            relative, measures, accepted = future.result()
            stats[relative] = measures
            rows.extend(accepted)
            write_json(output, {"sources": dict(sorted(stats.items())), "out_of_training_scope": missing,
                                "candidates": sorted(rows, key=lambda row: (row["source"], row["id"])),
                                "seconds": perf_counter() - started, "complete": len(stats) == len(jobs)})
    print(f"Examined {len(stats)} exports and retained {len(rows)} provisional native groups", flush=True)


if __name__ == "__main__":
    main()
