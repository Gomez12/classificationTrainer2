"""Measure family-first coverage as a complementary branch of 200-choice retrieval."""

import argparse
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import terms
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH
from teacher_wide_retrieval import candidate_policies, views


class FamilyIndex:
    def __init__(self, catalog):
        self.families = defaultdict(list)
        self.postings = defaultdict(list)
        for leaf in catalog.leaves:
            self.families[leaf.rsplit("/", 1)[0]].append(leaf)
        for family in self.families:
            parent = family.rsplit("/", 1)[0]
            for locale in catalog.languages:
                label = catalog.nodes[family][locale]
                context = catalog.nodes[parent][locale]
                weights = {token: .22 for token in terms(context)}
                words = terms(label)
                weights.update((token, 1.0) for token in words)
                if words:
                    weights[words[0]] = 1.23
                for token, value in weights.items():
                    self.postings[token].append((family, locale, value))
        self.inverse = {token: log(1 + len(self.families) / len({row[0] for row in rows}))
                        for token, rows in self.postings.items()}

    def search(self, query, language, lexical):
        scores = Counter()
        for token in dict.fromkeys(terms(query)):
            contributions = {}
            for key, strength in [(token, 1.0), *lexical.variants(token)]:
                if key not in self.inverse:
                    continue
                inverse = self.inverse[key]
                for family, locale, weight in self.postings[key]:
                    if locale.split("-")[0] == language.split("-")[0]:
                        weight *= 1.15
                    identifier = (family, locale)
                    contributions[identifier] = max(contributions.get(identifier, 0), strength * weight * inverse)
            scores.update(contributions)
        best = defaultdict(float)
        for (family, _), value in scores.items():
            best[family] = max(best[family], value)
        return sorted(best, key=lambda family: (-best[family], family))


def candidate_arms(row, baseline, index, lexical, keep):
    evidence, language = row["evidence"], row["language"]
    title, _ = views(row)
    independent = index.search(title or evidence[:420], language, lexical)[:30]
    siblings = list(dict.fromkeys(path.rsplit("/", 1)[0] for path in baseline[:24]))
    lexical_scores = dict(lexical.retrieve(evidence, 1600, language))
    proposals = []
    for family in dict.fromkeys([*siblings, *independent]):
        associated = index.families[family]
        choices = sorted(associated, key=lambda path: (-lexical_scores.get(path, 0), path))
        proposals.extend(choices[:3])
    completed = list(dict.fromkeys(baseline[:keep] + proposals + baseline))[:WIDTH]
    if len(completed) != WIDTH:
        raise ValueError("The family augmentation changed the number of candidates")
    return {"reference": baseline, "family_augmented": completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 candidates")
    start = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    lexical, families = ProductSearch(catalog), FamilyIndex(catalog)
    output = ROOT / config["output"]
    panels = {}
    for name, item in config["panels"].items():
        rows = read_json(ROOT / item["path"])
        counts = defaultdict(Counter)
        end, cases = [], []
        for row in rows:
            baseline = (row["paths"] if item["policy"] == "protected_fusion" else
                        candidate_policies(row, catalog, lexical, config["seed"])["protected_fusion"])
            arms = candidate_arms(row, baseline, families, lexical, config["protected_prefix"])
            truth = row["expected"]
            if truth:
                family = truth.rsplit("/", 1)[0]
                for arm, paths in arms.items():
                    counts[arm].update(eligible=1, exact=truth in paths,
                                       family=any(p.rsplit("/", 1)[0] == family for p in paths))
                if (truth in arms["reference"]) != (truth in arms["family_augmented"]):
                    cases.append({"id": row["id"], "expected": truth, "recovered": truth in arms["family_augmented"]})
            end.append({**row, "paths": arms["family_augmented"]})
        prepared = output.with_name(output.stem + f"-{name.replace(' ', '-')}.json")
        write_json(prepared, end)
        panels[name] = {"metrics": counts, "changes": cases,
                        "boards": {"path": prepared.relative_to(ROOT).as_posix(), "sha256": digest(prepared)}}
    elapsed = perf_counter() - start
    cases = sum(board["metrics"]["reference"]["eligible"] for board in panels.values())
    write_json(output, {"width": WIDTH, "panels": panels, "seconds": elapsed,
                        "paired_cases": cases, "paired_cases_per_minute": cases * 60 / elapsed})


if __name__ == "__main__":
    main()
