"""Measure whether corroborated technical standards recover missing catalog choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, DESCRIPTION_FIELDS, TITLE_FIELDS
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def structured_evidence(evidence, technical, declaration):
    titles, descriptions = [], []
    for part in evidence.split(" | "):
        key, sep, value = part.partition(": ")
        if not sep:
            continue
        key = folding(key)
        if key in TITLE_FIELDS:
            titles.append(COMPATIBILITY.split(value, maxsplit=1)[0])
        if key in DESCRIPTION_FIELDS:
            descriptions.append(COMPATIBILITY.split(value, maxsplit=1)[0])
    roles = titles or descriptions
    words = set().union(*(technical.words(technical.STANDARD.sub("", text)) for text in roles))
    primary = set().union(*(technical.standard_keys(text) for text in titles + descriptions))
    typed, _, _ = declaration(evidence)
    keys = {key for key in primary | typed if key[0] != "skg"}
    if not words or any(count > 1 for count in Counter(scheme for scheme, _ in keys).values()):
        return set(), words
    return keys, words


class StandardOptions:
    def __init__(self, catalog, lexical, technical, declaration):
        self.catalog = catalog
        self.technical = technical
        self.declaration = declaration
        self.index = technical.TechnicalRetrieval(catalog, lexical)

    def candidates(self, sample, incumbent):
        keys, words = structured_evidence(sample["evidence"], self.technical, self.declaration)
        accepted = defaultdict(set)
        coverage = defaultdict(set)
        for key in sorted(keys & self.index.by_standard.keys()):
            for leaf, role in self.index.by_standard[key].items():
                overlap = {term for term in role if self.technical.overlaps_role(words, (term,))}
                if overlap:
                    coverage[leaf].add(key)
                    accepted[leaf].update(overlap)
        position = {path: i for i, path in enumerate(incumbent)}

        def order(leaf):
            return (-len(coverage[leaf]), -len(accepted[leaf]), position.get(leaf, len(incumbent)), leaf)

        return sorted(accepted, key=order), keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime import technical_retrieval
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.typed_standard_gate import declared

    catalog = Catalog(CATALOG)
    valid = set(catalog.leaves)
    exact, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    standards = StandardOptions(catalog, lexical, technical_retrieval, declared)
    results = {}

    def build(row):
        frozen = menu_views(exact, row, terms, evidence_terms)
        return candidate_menus(row, frozen, lexical, role, product_fields)["fused_eight"]

    for name, data in config["cohorts"].items():
        baseline = ({row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(data["menus"])}
                    if data.get("menus") else {})
        metrics, counts = defaultdict(Counter), Counter()
        examples, outputs = [], []
        for row in normalized_rows(data["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The complete standard candidate comparison did not finish")
            counts["records"] += 1
            identity = row["id"]
            if not baseline and "technical_designation" not in row["signals"]:
                continue
            original = baseline[identity] if baseline else build(row)
            options, codes = standards.candidates(row, original)
            fresh = [leaf for leaf in options if leaf not in original]
            counts["recognized_unambiguous_codes"] += bool(codes)
            counts["role_supported_candidates"] += bool(options)
            counts["role_supported_missing_candidate"] += bool(fresh)
            keep_six = merge_menu(original[:6], fresh[:2], original)
            keep_four = merge_menu(original[:4], fresh[:3], original)
            expected = row.get("expected")
            policies = {"fused_eight": original, "standard_keep_six": keep_six, "standard_keep_four": keep_four}
            for policy, menu in policies.items():
                if len(menu) > 8 or len(menu) != len(set(menu)) or set(menu) - valid:
                    raise ValueError("A standard candidate list did not preserve catalog validity")
                record_measure(metrics[policy], menu, original, expected)
                metrics[policy]["changed_menu"] += menu != original
            if fresh and len(examples) < 40:
                examples.append({"id": identity, "source": row["source"], "codes": sorted(codes), "options": options,
                                 "introduced": fresh, "expected": expected, "evidence": row["evidence"],
                                 "expected_added": expected in keep_six and expected not in original,
                                 "expected_erased": expected in original and expected not in keep_six})
            outputs.append({"id": identity, "menus": policies})
        if baseline and (len(outputs) != len(baseline) or {row["id"] for row in outputs} != baseline.keys()):
            raise ValueError("The standard comparison changed the cohort")
        results[name] = {"counts": dict(counts), "metrics": metrics, "examples": examples,
                         "menus": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", outputs)}
    receipt = FOLDER / f"{config['id']}.json"
    report = {"cohorts": results, "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase="Compared exact technical-standard options with the frozen shortlist",
                   hill_metrics={f"{name} extra options": stats["counts"].get("role_supported_missing_candidate", 0)
                                 for name, stats in results.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
