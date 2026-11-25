"""Constrain experiments to an explicit rating supported by official catalog siblings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from baseline import summarize
from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from catalog_coverage import CatalogPaths, caption_text
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, DESCRIPTION_FIELDS, TITLE_FIELDS
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_rank_margin import choose, load_arm
from hill_rating_panel import RATING, ratings
from teacher import CATALOG, FOLDER, RELEASE, update_current


STAR_MARKS = re.compile(r"\bskg[®™]?\s*(\*{1,3})(?![*+])", re.IGNORECASE)
RATING_WORDS = re.compile(r"\bskg[®™]?\s*([1-3])\s*(?:sterren|sterne?|stars?|étoiles?)\b", re.IGNORECASE)
RATING_CODE = re.compile(r"\bskg[®™]?([1-3])\b", re.IGNORECASE)
RATING_FIELD_CODE = re.compile(r"\bskg[®™]?\s*([1-3])\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(?:niet|geen|zonder|not|without|non|sans|kein\w*|nicht|ohne)\b", re.IGNORECASE)
RATING_FIELDS = {"keurmerk", "certificering", "certification", "zertifizierung", "skg", "veiligheidsklasse",
                 "security rating", "sicherheitsklasse", "classe de sécurité"}


def explicit_rating(evidence):
    signals = set()
    for part in evidence.split(" | "):
        field, _, value = part.partition(": ")
        key = folding(field.casefold().removeprefix("product property "))
        named_rating = key in RATING_FIELDS or key.startswith("inbraakwerendheidsklasse")
        if key not in TITLE_FIELDS | DESCRIPTION_FIELDS and not named_rating:
            continue
        for clause in re.split(r"[\n;]+", value):
            product = COMPATIBILITY.split(clause, maxsplit=1)[0]
            for expression in (STAR_MARKS, RATING_WORDS, RATING_FIELD_CODE if named_rating else RATING_CODE):
                for match in expression.finditer(product):
                    # A negative assertion is not a positive rating for the supplied article.
                    context = product[max(0, match.start() - 26):match.end() + 12]
                    if not NEGATION.search(context):
                        signals.add(len(match.group(1)) if expression is STAR_MARKS else int(match.group(1)))
            if key == "skg" and product.strip() in {"*", "**", "***", "1", "2", "3"}:
                marks = product.strip()
                signals.add(int(marks) if marks.isdigit() else len(marks))
    return next(iter(signals)) if len(signals) == 1 else None


class RatingCatalog:
    def __init__(self, catalog):
        self.rating = {}
        groups = defaultdict(dict)
        for leaf, translated in CatalogPaths(catalog).paths.items():
            found = set().union(*(ratings(label) for path in translated.values() for label in path))
            if len(found) != 1:
                continue
            self.rating[leaf] = found.pop()
            key = tuple((lang, tuple(RATING.sub("skg", caption_text(label)) for label in translated[lang]))
                        for lang in sorted(translated))
            groups[key][leaf] = self.rating[leaf]
        self.peers = {leaf: group for group in groups.values() if len(group) > 1 for leaf in group}

    def decide(self, row, evidence, *, substitute):
        current = row["prediction"]
        if current not in self.rating:
            return current
        marker = explicit_rating(evidence)
        if marker == self.rating[current]:
            return current
        if not marker or not substitute:
            return None
        matching = [leaf for leaf, rating in self.peers.get(current, {}).items()
                    if rating == marker and leaf in row["menu"]]
        return matching[0] if len(matching) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    rating = RatingCatalog(catalog)
    policies = [("review_mismatch", False, False), ("match_catalog_rating", True, False)]
    if config.get("compare_explicit_substitution"):
        policies.append(("explicit_substitution", True, True))
    panels = {}
    for name, cohort in config["panels"].items():
        baseline = load_arm(cohort["results"])
        if policy := cohort.get("rank_margin_policy"):
            baseline = [choose(row, policy) for row in baseline]
        evidence = {row["id"]: row["evidence"] for row in normalized_rows(cohort["evidence"])}
        treatments = {"baseline": baseline}
        examples = []
        for method, substitute, keep_unresolved in policies:
            chosen = []
            treatments[method] = chosen
            for before in baseline:
                selected = rating.decide(before, evidence[before["id"]], substitute=substitute)
                if keep_unresolved and selected is None:
                    selected = before["prediction"]
                chosen.append({**before, "prediction": selected})
                if before["prediction"] != selected and len(examples) < 24:
                    examples.append({"id": before["id"], "method": method, "original": before["prediction"],
                                     "selected": selected, "expected": before["expected"]})
        panels[name] = {"scores": {method: summarize(rows) for method, rows in treatments.items()},
                        "paired": {method: paired_measures(zip(baseline, rows)) for method, rows in treatments.items()},
                        "groups": len({row["group"] for row in baseline}), "examples": examples}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"rated_catalog_paths": len(rating.rating), "paths_with_equivalent_variants": len(rating.peers),
                        "panels": panels, "seconds": monotonic() - started})
    update_current(phase="Audited rating-aware decisions with the catalog and saved model scores",
                   scores={name: panel["scores"] for name, panel in panels.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
