"""Evaluate a catalog family-first alternative to flat level-four retrieval."""

import argparse
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

from breadth_retrieval import WeightedIndex, normalized_rows, query_weights
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


class FamilyOptions:
    def __init__(self, catalog, terms, evidence_terms, search_type):
        self.terms = terms
        self.evidence_terms = evidence_terms
        self.children = defaultdict(list)
        for leaf in catalog.leaves:
            self.children[leaf.rpartition("/")[0]].append(leaf)
        parent_catalog = SimpleNamespace(leaves=sorted(self.children), languages=catalog.languages, nodes=catalog.nodes)
        self.exact = WeightedIndex(parent_catalog, terms)
        self.lexical = search_type(parent_catalog)
        self.captions = {
            leaf: {locale: tuple(dict.fromkeys(terms(value))) for locale, value in labels.items()}
            for leaf in catalog.leaves for labels in (catalog.nodes[leaf],)
        }

    def children_for(self, family, query, language):
        preferred = language.split("-")[0]
        ranking = []
        for leaf in self.children[family]:
            best = 0
            for locale, tokens in self.captions[leaf].items():
                points = sum(query.get(token, 0) * (1.35 if i == 0 else 1.0) for i, token in enumerate(tokens))
                bias = 1.12 if locale.split("-")[0] == preferred else 1.0
                best = max(best, points * bias / sqrt(max(1, len(tokens))))
            if best:
                ranking.append((best, leaf))
        return sorted(ranking, key=lambda pair: (-pair[0], pair[1]))

    def extra_families(self, record, incumbent):
        evidence, language = record["evidence"], record["language"]
        query = query_weights(evidence, self.evidence_terms)
        parents_a = self.exact.weighted(query, language)
        parents_b = [path for path, _ in self.lexical.retrieve(evidence, 8, language)]
        parents = ranked_union(((1.0, parents_a), (1.0, parents_b)))
        known = {leaf.rpartition("/")[0] for leaf in incumbent}
        options = []
        for family in parents:
            if family in known:
                continue
            children = self.children_for(family, query, language)
            if children:
                options.append(children[0][1])
            if len(options) == 2:
                break
        return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms

    catalog = Catalog(CATALOG)
    leaves = set(catalog.leaves)
    search = FamilyOptions(catalog, terms, evidence_terms, ProductSearch)
    results = {}
    total = 0
    for name, cohort in config["cohorts"].items():
        baseline = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])}
        metrics, examples, archive = defaultdict(Counter), [], []
        for row in normalized_rows(cohort["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("Incomplete catalog family comparison")
            identity = row["id"]
            menu = baseline[identity]
            family = search.extra_families(row, menu)
            variants = {"fused_eight": menu,
                        "family_reserve_one": merge_menu(menu[:7], family[:1], menu),
                        "family_reserve_two": merge_menu(menu[:6], family, menu)}
            expected = row["expected"]
            for policy, options in variants.items():
                if set(options) - leaves or len(options) != len(set(options)):
                    raise ValueError("The family-first shortlist contains an invalid choice")
                record_measure(metrics[policy], options, menu, expected)
                metrics[policy]["changed"] += menu != options
            if expected and expected not in menu and expected in family and len(examples) < 20:
                examples.append({"id": identity, "source": row["source"], "expected": expected,
                                 "candidates": variants, "evidence": row["evidence"]})
            archive.append({"id": identity, "menus": variants})
            total += 1
            if total % 150 == 0:
                update_current(phase=f"Audited family-first candidates for {total:,} groups", device="cpu",
                               hill_metrics={"family options compared": total})
        if {row["id"] for row in archive} != set(baseline) or len(archive) != len(baseline):
            raise ValueError("The family-first comparison altered the input sample")
        results[name] = {"metrics": metrics, "examples": examples,
                         "menus": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", archive)}
    output = FOLDER / f"{config['id']}.json"
    report = {"cohorts": results, "records": total, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Measured family reserve recall for {total:,} matched products", device="cpu",
                   hill_metrics={"family options compared": total},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
