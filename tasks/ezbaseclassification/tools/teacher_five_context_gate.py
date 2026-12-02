"""Evaluate explicit catalog context when multiple paths share one leaf caption."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


ITEM_FIELDS = {"artikel", "supplied item", "article fourni", "name", "article name", "articlename",
               "artikelbezeichnung", "désignation", "productnaam"}
CONTEXT_FIELDS = {"productsoort", "produktart", "product type", "type de produit"}


class ContextIndex:
    def __init__(self, catalog):
        self.catalog = catalog
        self.leaves = defaultdict(set)
        self.contexts = defaultdict(set)
        for leaf in catalog.leaves:
            for locale in catalog.languages:
                branch, section, family, caption = catalog.labels(leaf, locale)
                if not all((branch, section, family, caption)):
                    continue
                name = literal(caption)
                self.leaves[locale, name].add(leaf)
                for context in (family, f"{section} / {family}", f"{branch} / {section} / {family}"):
                    self.contexts[locale, name, literal(context)].add(leaf)

    def inspect(self, evidence, language, menu):
        names, contexts, other = set(), set(), False
        for piece in evidence.split(" | "):
            key, sep, value = piece.partition(": ")
            if sep and value.strip() and literal(key) in ITEM_FIELDS:
                names.add(literal(value))
            elif sep and value.strip() and literal(key) in CONTEXT_FIELDS:
                contexts.add(literal(value))
            elif piece.strip():
                other = True
        if len(names) != 1:
            return "baseline", None
        locale = self.catalog.language(language)
        name, = names
        all_matches = self.leaves[locale, name]
        exact = all_matches.intersection(menu)
        if len({leaf.rsplit("/", 1)[0] for leaf in exact}) < 2:
            return "baseline", None
        if len(contexts) == 1:
            raw, = contexts
            matches = self.contexts[locale, name, raw]
            if len(matches) == 1:
                leaf, = matches
                if leaf in exact and not other:
                    return "explicit context", leaf
        elif not contexts and not other:
            return "unspecified duplicate context", None
        return "baseline", None


def record(metrics, expected, output):
    if expected:
        metrics.update(eligible=1, exact=output == expected, wrong=output not in (None, expected),
                       abstained=output is None)
    else:
        metrics.update(controls=1, reviewed=output is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Input changed: {path}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    index = ContextIndex(catalog)
    reports = {}
    for name, entry in config["cohorts"].items():
        source = read_json(ROOT / entry["source"])
        board = read_json(ROOT / entry["scores"])
        if board["catalog"] != catalog.version or board["adapters"]["reference"] != config["reference"]:
            raise ValueError("Unexpected baseline catalog or adapter")
        panel = entry.get("panel", name)
        primary = board["panels"][panel]["cases"]
        alternate = board["panels"][panel + "-alternate"]["cases"]
        aligned = pair(primary, alternate, "reference", 0.5)
        outcomes = {"baseline": Counter(), "challenger": Counter()}
        activations, changed = Counter(), []
        groups = defaultdict(list)
        for sample, scored in zip(source, aligned, strict=True):
            if any(sample[key] != scored[key] for key in ("id", "expected", "paths")):
                raise ValueError("Catalog context comparison boards differ")
            retrieved = decision(scored)
            reason, resolved = index.inspect(sample["evidence"], sample["language"], sample["paths"])
            selected = retrieved if reason == "baseline" else resolved
            activations.update([reason])
            record(outcomes["baseline"], sample["expected"], retrieved)
            record(outcomes["challenger"], sample["expected"], selected)
            if sample.get("context_group"):
                groups[sample["context_group"]].append((sample["expected"] or None, retrieved, selected))
            if selected != retrieved:
                changed.append({"id": sample["id"], "expected": sample["expected"],
                                "baseline": retrieved, "challenger": selected, "reason": reason})
        reports[name] = {"cases": len(source), "outcomes": outcomes, "activations": activations, "changes": changed,
                         "groups": {"count": len(groups),
                                    "baseline_exact": sum(all(a == b for a, b, _ in group) for group in groups.values()),
                                    "challenger_exact": sum(all(a == c for a, _, c in group) for group in groups.values())}}
    elapsed = perf_counter() - started
    count = sum(v["cases"] for v in reports.values())
    write_json(ROOT / config["output"], {"panels": reports, "seconds": elapsed, "paired_cases": count,
                                        "paired_cases_per_minute": count * 60 / elapsed})


if __name__ == "__main__":
    main()
