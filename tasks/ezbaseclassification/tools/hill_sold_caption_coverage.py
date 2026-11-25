"""Measure shortlist coverage using item captions without a full assortment path."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows, query_weights, WeightedIndex
from catalog_coverage import caption_text
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, CaptionIndex
from hill_catalog_wide_coverage import ASSORTMENT_FIELDS, ORDER_FIELDS, CatalogAnchor
from hill_fresh_native import caption_anchor
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def reduce_evidence(evidence):
    """Remove exact assortment and translated catalog paths from diagnostic probes."""
    parts = []
    for part in evidence.split(" | "):
        field, _, value = part.partition(": ")
        nested, _, payload = value.partition(": ")
        if caption_text(field) in ASSORTMENT_FIELDS or caption_text(nested) in ASSORTMENT_FIELDS:
            continue
        if value.count(" / ") >= 3 or payload.count(" / ") >= 3:
            continue
        parts.append(part)
    return " | ".join(parts)


class SoldCaption:
    def __init__(self, catalog, titles, descriptions):
        self.anchor = CatalogAnchor(catalog, titles, descriptions)
        self.native = CaptionIndex(catalog)

    def proposed(self, evidence, native):
        explicit, titles = set(), set()
        for part in evidence.split(" | "):
            field, _, value = part.partition(": ")
            key = caption_text(field)
            if key in self.anchor.titles:
                titles.add(caption_text(COMPATIBILITY.split(value, maxsplit=1)[0]))
                continue
            if key in self.anchor.descriptions:
                field, _, value = value.partition(": ")
                key = caption_text(field)
            if key in ORDER_FIELDS and value:
                explicit.add(caption_text(value))
        if len(explicit) > 1 or len(titles) > 1:
            return None, "conflicting_fields"
        term = next(iter(explicit or titles), None)
        exact = self.anchor.leaves.get(term, ())
        if len(exact) == 1:
            proposal = next(iter(exact))
            if explicit:
                for other in titles:
                    title_matches = self.anchor.leaves.get(other, ())
                    parent = proposal.rsplit("/", 1)[0]
                    if title_matches and proposal not in title_matches and other not in self.anchor.parent_captions[parent]:
                        return None, "conflicting_roles"
            return proposal, "literal_sold_caption"
        if native and not exact:
            anchored = caption_anchor(self.native, evidence)
            if anchored:
                return anchored[0], "native_caption_corroboration"
        return None, "multiple_captions" if exact else "no_unique_caption"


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
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(CATALOG)
    changes = progress["catalog_refresh"]["comparison"]
    valid = set(catalog.leaves) - set(changes.get("removed_paths", ())) - set(changes.get("changed_descriptions", ()))
    exact = WeightedIndex(catalog, terms)
    captions = SoldCaption(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    report = {}
    paired = 0
    for key, cohort in config["cohorts"].items():
        native = "menus" in cohort
        menus = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])} if native else {}
        metrics = defaultdict(Counter)
        hits = defaultdict(Counter)
        examples = defaultdict(list)
        seen = set()
        updated = started

        def results():
            nonlocal paired, updated
            for row in normalized_rows(cohort["panel"]):
                if monotonic() >= stop:
                    raise TimeoutError("The catalog comparison exceeded its bound")
                identity, expected = row["id"], row["expected"]
                if identity in seen:
                    raise ValueError("Repeated source identity")
                seen.add(identity)
                if expected and expected not in valid:
                    continue
                evidence = row["evidence"] if native else reduce_evidence(row["evidence"])
                if native:
                    base = menus[identity]
                else:
                    _, general = exact.retrieve(evidence_terms(evidence), row["language"])
                    weighted = exact.weighted(query_weights(evidence, terms), row["language"])
                    base = merge_menu(general[:4], weighted, general)
                proposal, basis = captions.proposed(evidence, native)
                boosted = merge_menu(base[:2], [proposal] if proposal in valid else [], base)
                appended = merge_menu(base, [proposal] if proposal in valid else [], width=9)
                options = {"reference": base, "caption_reserve": boosted, "caption_append": appended}
                for level in ("all", f"format::{row['format']}", f"basis::{basis}", f"source::{row['source']}"):
                    metrics[level].update({"records": 1, "exact": bool(expected), "proposed": bool(proposal),
                                           "wrong_proposal": bool(proposal and proposal != expected)})
                    metrics[level].update({name: bool(expected and expected in menu) for name, menu in options.items()})
                if expected:
                    hits[expected].update({"count": 1, **{name: expected in menu for name, menu in options.items()}})
                improvement = next((name for name, menu in options.items() if expected and expected not in base and expected in menu), None)
                for bucket, keep in (("rescued", improvement is not None), ("wrong", proposal and proposal != expected),
                                     ("unresolved", expected and expected not in appended)):
                    if keep and len(examples[bucket]) < 12:
                        examples[bucket].append({"id": identity, "expected": expected, "proposal": proposal,
                                                 "basis": basis, "evidence": evidence, "reference": base})
                paired += 1
                if monotonic() - updated >= 30:
                    updated = monotonic()
                    update_current(phase=f"Compared sold-item retrieval on {paired:,} paired probes",
                                   hill_metrics={"paired cases": paired, "current leaves": len(hits)}, device="cpu")
                yield {**row, "evidence": evidence, "caption_basis": basis, "caption_candidate": proposal, "menus": options}

        trace = persist(FOLDER / f"{config['id']}-{key}.jsonl.gz", results())
        if native and seen != menus.keys():
            raise ValueError("Source products and reference menus have different identities")
        report[key] = {"metrics": metrics, "trace": trace, "examples": examples, "leaves": len(hits),
                       "leaf_reach": {name: {"any": sum(value[name] > 0 for value in hits.values()),
                                             "all": sum(value[name] == value["count"] for value in hits.values())}
                                      for name in ("reference", "caption_reserve", "caption_append")}}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"seconds": monotonic() - started, "paired": paired, "panels": report})
    update_current(phase=f"Measured sold-caption support on {paired:,} cases",
                   hill_metrics={name: panel["leaf_reach"] for name, panel in report.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
