"""Compare catalog leaf retrieval when sellable objects and their qualifiers agree."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from catalog_coverage import caption_text, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY
from hill_catalog_wide_coverage import ASSORTMENT_FIELDS
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


TRANSLATED_SPECIFICATIONS = tuple(caption_text(f"{labels[3]} (") for labels in LOCALIZED.values())


def reduced_evidence(evidence):
    parts = []
    for part in evidence.split(" | "):
        field, _, value = part.partition(": ")
        nested, _, _ = value.partition(": ")
        if caption_text(field) in ASSORTMENT_FIELDS or caption_text(nested) in ASSORTMENT_FIELDS:
            continue
        if caption_text(field).startswith(TRANSLATED_SPECIFICATIONS) and value.count(" / ") >= 3:
            continue
        parts.append(part)
    return " | ".join(parts)


class QualifiedOptions:
    def __init__(self, catalog, lexical, terms, product_fields):
        self.catalog = catalog
        self.lexical = lexical
        self.terms = terms
        self.product_fields = product_fields
        self.captions = {path: [tuple(terms(caption)) for caption in labels.values()]
                         for path, labels in catalog.nodes.items() if path.count("/") == 3}

    @lru_cache(maxsize=4096)
    def related_terms(self, word):
        return {word: 1.0, **dict(self.lexical.variants(word))}

    def matches(self, query, vocabulary):
        hits = Counter()
        for word in query:
            for other, score in self.related_terms(word).items():
                if other in vocabulary:
                    hits[other] = max(hits[other], score)
        return hits

    def rank(self, row, base):
        title, details, attributes = self.product_fields(row["evidence"])
        title = COMPATIBILITY.split(title or "", maxsplit=1)[0]
        details = COMPATIBILITY.split(details or "", maxsplit=1)[0]
        focus = set(self.terms(title))
        if not focus:
            return [], [], []
        traits = set(self.terms(f"{attributes} {details[:360]}")) - focus
        full = [leaf for leaf, _ in self.lexical.retrieve(row["evidence"], 96, row["language"])]
        by_name = [leaf for leaf, _ in self.lexical.retrieve(title, 72, row["language"])]
        query = f"{title}. {attributes}. {details[:250]}"
        by_sale = [leaf for leaf, _ in self.lexical.retrieve(query, 72, row["language"])]
        pooled = ranked_union(((1, full), (1.35, by_name), (1.15, by_sale)))
        vocabulary = {token for leaf in pooled for caption in self.captions[leaf] for token in caption}
        names = self.matches(focus, vocabulary)
        qualifiers = self.matches(traits, vocabulary)
        scores = []
        for rank, leaf in enumerate(pooled):
            if leaf in base:
                continue
            best = 0.0
            for caption in self.captions[leaf]:
                if not caption:
                    continue
                anchors = [names[word] for word in caption if word in names]
                if not anchors:
                    continue
                extra = [qualifiers[word] for word in caption if word in qualifiers and word not in names]
                if not extra:
                    continue
                score = 1.6 * max(anchors) + names.get(caption[0], 0) + sum(extra[:4]) / len(caption)**0.5
                best = max(best, score)
            if best:
                scores.append((-(best + 5 / (rank + 8)), rank, leaf))
        qualified = [leaf for _, _, leaf in sorted(scores)]
        return qualified, pooled, by_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import product_fields

    catalog = Catalog(CATALOG)
    comparison = progress["catalog_refresh"]["comparison"]
    missing = set(comparison.get("removed_paths", ())) | set(comparison.get("changed_descriptions", ()))
    known = set(catalog.leaves) - missing
    weighted = WeightedIndex(catalog, terms)
    method = QualifiedOptions(catalog, ProductSearch(catalog), terms, product_fields)
    total, report = 0, {}
    for name, cohort in config["cohorts"].items():
        metrics = defaultdict(Counter)
        diagnosed, examples, hits = Counter(), defaultdict(list), defaultdict(set)
        menus = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])} if "menus" in cohort else None
        seen = set()
        updated = started

        def results():
            nonlocal total, updated
            for row in normalized_rows(cohort["panel"]):
                if monotonic() >= stop:
                    raise TimeoutError("Qualifier coverage comparison exceeded its bound")
                identity, expected = row["id"], row["expected"]
                if identity in seen:
                    raise ValueError("A product appeared twice in the panel")
                seen.add(identity)
                if expected in missing:
                    continue
                evidence = row["evidence"] if menus is not None else reduced_evidence(row["evidence"])
                row = {**row, "evidence": evidence}
                if cohort.get("sample_modulus") and int(expected.rsplit("/", 1)[-1]) % cohort["sample_modulus"]:
                    continue
                if menus is None:
                    _, general = weighted.retrieve(evidence_terms(evidence), row["language"])
                    focus = weighted.weighted(query_weights(evidence, terms), row["language"])
                    base = merge_menu(general[:4], focus, general)
                else:
                    base = menus[identity]
                suggestions, pool, title = method.rank(row, base)
                qualified = [leaf for leaf in suggestions if leaf in known]
                options = {"reference": base, "qualifier_reserve": merge_menu(base[:7], qualified[:1], base),
                           "qualifier_append": merge_menu(base, qualified[:2], width=10)}
                for key, menu in options.items():
                    record_measure(metrics[key], menu, base, expected)
                    if expected and expected in menu:
                        hits[key].add(expected)
                if expected and expected not in base:
                    diagnosed.update({"missing exact": 1, "in broad lexical pool": expected in pool,
                                      "in sold title lexical": expected in title, "in qualified set": expected in qualified,
                                      "in top two qualified": expected in qualified[:2]})
                    bucket = "rescued" if expected in qualified[:2] else "still_missing"
                    if len(examples[bucket]) < 16:
                        examples[bucket].append({"id": identity, "expected": expected, "evidence": evidence[:600],
                                                 "expected_caption": catalog.nodes[expected][catalog.language(row["language"], expected)],
                                                 "rank": qualified.index(expected) + 1 if expected in qualified else None,
                                                 "proposals": qualified[:2]})
                total += 1
                if monotonic() - updated >= 30:
                    updated = monotonic()
                    update_current(phase=f"Measured item and qualifier agreement on {total:,} paired products",
                                   hill_metrics={"paired cases": total, "cohort": name}, device="cpu")
                yield {"id": identity, "expected": expected, "menus": options}

        trace = persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", results())
        if menus is not None and seen != menus.keys():
            raise ValueError("Panel row identities and frozen menus differ")
        report[name] = {"metrics": metrics, "omissions": diagnosed, "examples": examples,
                        "distinct_reached": {key: len(leaves) for key, leaves in hits.items()}, "menus": trace}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"panels": report, "paired": total, "seconds": monotonic() - started})
    update_current(phase=f"Compared {total:,} qualifier-informed shortlists",
                   hill_metrics={key: panel["distinct_reached"] for key, panel in report.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
