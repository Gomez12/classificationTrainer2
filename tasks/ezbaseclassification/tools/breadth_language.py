"""Compare fallback language recognition on large synthetic and real article panels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from breadth_datasets import folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current

CONTEXT_FIELDS = {
    "brand", "marke", "merk", "marque", "kind", "type", "range", "group", "groep", "gamme", "produktreihe",
    "specificationheader", "specificationfooter", "application", "toepassing", "verwendung",
    "for reference only, not supplied", "ter referentie, niet meegeleverd",
}
PREFIX = {"nl-NL": "nl", "en": "en", "fr": "fr", "de": "de"}


def primary(tag):
    return tag.split("-")[0]


def values(evidence):
    for piece in evidence.split(" | "):
        name, separator, content = piece.partition(": ")
        if not separator:
            yield piece
        elif name.casefold() not in CONTEXT_FIELDS and not name.casefold().startswith("reference"):
            yield content


class CatalogPhrases:
    def __init__(self, catalog):
        index = defaultdict(set)
        for leaf in catalog.leaves:
            for locale, label in catalog.nodes[leaf].items():
                words = tuple(folding(label).split())
                if len(words) >= 2 and any(word.isalpha() for word in words):
                    index[words].add(primary(locale))
        self.width = max(map(len, index))
        self.index = {words: next(iter(languages)) for words, languages in index.items() if len(languages) == 1}

    def vote(self, evidence):
        votes = Counter()
        for text in values(evidence):
            words = tuple(folding(text).split())[:80]
            for start in range(len(words)):
                stop = min(len(words), start + self.width)
                for end in range(stop, start + 1, -1):
                    if language := self.index.get(words[start:end]):
                        score = (end - start) * 2 + (start == 0 and end == len(words))
                        votes[language] = max(votes[language], score)
                        break
        rankings = votes.most_common()
        if not rankings:
            return "und"
        lead, score = rankings[0]
        rival = rankings[1][1] if len(rankings) > 1 else 0
        return lead if score >= 4 and score >= rival + 2 else "und"


def update(stats, result, gold, original):
    stats["records"] += 1
    stats["assigned"] += result != "und"
    stats["und"] += result == "und"
    if gold:
        stats["reference_available"] += 1
        stats["correct"] += gold == result
        stats["wrong"] += result not in {"und", gold}
        stats["correct_recoveries"] += original == "und" and gold == result


def assess(catalog, kinds, config, manifests, decode, rows, progress):
    from runtime.ingest import Product

    phrase = CatalogPhrases(catalog)
    vocab = kinds(catalog)
    known = config["verified_source_locales"]
    reports = {}
    traces = {}
    changed_examples = []
    for scope, description in manifests.items():
        controls = defaultdict(Counter)
        by_shape = defaultdict(lambda: defaultdict(Counter))
        recorded = FOLDER / f"language-{scope}.jsonl.gz"
        with recorded.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=2) as output:
            for record in rows(description):
                key, shape, article, target = decode(scope, record, known)
                product = Product(shape, key, key, None, article["evidence"], article["language"])
                original = primary(product.language)
                if scope == "masked_declared_native":
                    if target is None:
                        continue
                    # Mask tags only where the original declared file language is known.
                    product = replace(product, language="und")
                    original = "und"
                if original == "und":
                    word = primary(vocab.assign(product).language)
                    match = phrase.vote(product.evidence)
                    combined = match if match != "und" and word in {"und", match} else word if match == "und" else "und"
                else:
                    word = match = combined = original
                policies = {"parsed": original, "catalog_words": word, "catalog_phrases": match,
                            "word_or_agreeing_phrase": combined}
                if config.get("include_consensus"):
                    policies["consensus_only"] = word if word == match else "und"
                for method, tag in policies.items():
                    update(controls[method], tag, target, original)
                    update(by_shape[shape][method], tag, target, original)
                if target and original == "und" and combined != "und" and len(changed_examples) < 24:
                    if combined != target or len(changed_examples) < 10:
                        changed_examples.append({"id": key, "scope": scope, "format_or_source": shape,
                                                 "expected": target, "policies": policies})
                output.write((json.dumps({"id": key, "shape": shape, "target": target, "policy": policies})
                              + "\n").encode())
        reports[scope] = {"policies": controls, "by_format_or_source": by_shape}
        traces[scope] = {"path": recorded.relative_to(ROOT).as_posix(), "sha256": digest(recorded)}
        update_current(phase=f"Measured {controls['parsed']['records']:,} {scope} language cases")
    return reports, traces, changed_examples


def source_rows(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("Language experiment input trace changed")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def decode(scope, row, known):
    if scope in {"supplier_shaped_development", "supplier_shaped_confirmation"}:
        return row["id"], row["format"], row, primary(row["fixture_language"])
    source = row["source_file"]
    gold = known.get(source) if scope == "masked_declared_native" else None
    return row["group_key"], source, row["article"], gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    for file, checksum in config["inputs"].items():
        if digest(ROOT / file) != checksum:
            raise ValueError(f"Language experiment input fingerprint changed: {file}")
    sys.path[:0] = [str(RELEASE), str(SOURCE_TASK / "tools")]
    from catalog_language import CatalogLanguage
    from runtime.catalog import Catalog
    catalog = Catalog(CATALOG)
    start = perf_counter()
    counts, traces, examples = assess(catalog, CatalogLanguage, config, config["panels"], decode, source_rows, progress)
    result = FOLDER / "breadth-language.json"
    write_json(result, {"panels": counts, "traces": traces, "examples": examples, "seconds": perf_counter() - start,
                        "scope": "language recognition only"})
    update_current(provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)},
                   hill_metrics={f"{scope}/{policy}/{measure}": metrics.get(measure, 0)
                                 for scope, panel in counts.items()
                                 for policy, metrics in panel["policies"].items()
                                 for measure in ("records", "correct", "wrong", "correct_recoveries", "assigned")},
                   phase="Saved the paired per-format and native language measurements", device="cpu")


if __name__ == "__main__":
    main()
