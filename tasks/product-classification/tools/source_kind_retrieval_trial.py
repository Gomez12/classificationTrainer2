"""Compare whether structured product-kind evidence improves the fixed role shortlist."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from role_retrieval import RoleRetrieval, product_fields, words
from source_failure_partition_trial import family


KIND_FIELDS = {"kind", "product type", "type de produit", "artikelsoort", "produktart"}
GENERIC = {"product", "produit", "artikel", "rest", "other", "divers", "parts", "pieces", "accessories",
           "accessoires", "toebehoren", "equipment", "tool", "tools", "outils", "gereedschap"}


def supplied_kind(evidence):
    values = []
    for piece in evidence.split(" | "):
        name, divider, value = piece.partition(": ")
        if divider and name.casefold() in KIND_FIELDS:
            important = {token for token in words(value) if token.isalpha() and token not in GENERIC}
            if important:
                values.append(value[:140])
    return " ".join(dict.fromkeys(values))


def corroborated(index, product, previous):
    kind = supplied_kind(product.evidence)
    if not kind or len(previous) != 8:
        return previous, "no_specific_kind"
    ranked = index.rank(product.evidence, product.language)
    if [leaf for leaf, _ in ranked[:8]] != previous:
        return previous, "sealed_search_override"
    typed = index.rank(f"Name: {kind}", product.language)[:12]
    if not typed:
        return previous, "no_kind_match"
    peak = typed[0][1]
    scores = dict(typed)
    confirmed = defaultdict(float)
    for leaf, score in typed:
        confirmed[family(leaf)] = max(confirmed[family(leaf)], score / peak)
    options = [
        (leaf, score / ranked[0][1] + 0.22 * (0.7 * scores.get(leaf, 0) / peak + 0.3 * confirmed[family(leaf)]))
        for leaf, score in ranked[6:24]
    ]
    alternatives = sorted(options, key=lambda row: (-row[1], row[0]))
    selected = [*previous[:6], *(leaf for leaf, _ in alternatives[:2])]
    return selected, "changed" if selected != previous else "unchanged"


def article_description(index, product, previous):
    title, description, _ = product_fields(product.evidence)
    description = description.partition(". ")[0].strip("[] ")[:180]
    description_words = tuple(words(description))
    if not title or len(previous) != 8 or len(description_words) < 2 or description_words == tuple(words(title)):
        return previous, "no_distinct_description"
    role = index.rank(product.evidence, product.language)
    if [leaf for leaf, _ in role[:8]] != previous:
        return previous, "sealed_search_override"
    secondary = index.rank(f"Name: {description}", product.language)[:12]
    if not secondary:
        return previous, "no_description_match"
    first = set(previous[:5])
    scores = defaultdict(float)
    for candidates, multiplier in ((role[:32], 1.0), (secondary, 0.65)):
        for position, (leaf, _) in enumerate(candidates):
            if leaf not in first:
                scores[leaf] += multiplier / (position + 4)
    alternatives = sorted(scores, key=lambda leaf: (-scores[leaf], leaf))
    selected = [*previous[:5], *alternatives[:3]]
    return selected, "changed" if selected != previous else "unchanged"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progression = read_json(folder / "progress.json")
    prior_number = spec["kind_retrieval"]["source_round"]
    prior = progression["rounds"][prior_number - 1]
    if prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("The matched shortlist reference requires a completed Teacher review")
    source = (ROOT / prior["diagnostics"]["path"]).resolve()
    if not source.is_relative_to(folder.resolve()) or digest(source) != prior["diagnostics"]["sha256"]:
        raise ValueError("The observed reference shortlist differs from its fingerprint")
    configuration = TASK / "experiments/configs" / f"{identifier(spec['session'])}-{prior_number:02}.json"
    if digest(configuration) != spec["kind_retrieval"]["config_sha256"]:
        raise ValueError("The evaluation configurations differ")
    selected = read_json(configuration)
    if any(selected[key] != spec[key] for key in ("sample_seed", "models", "panels", "catalog_version")):
        raise ValueError("Match the sealed development groups, model and catalog")
    recorded = {(row["suite"], row["id"]): row for row in read_jsonl(source) if row["method"] == "reference"}
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != prior["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The reference parser or catalog changed")
    package = "source_kind_trial_runtime"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, method="lexical-v2")
    engine.warm()
    index = RoleRetrieval(engine.catalog, engine.search, "role_chars")
    policies = {"kind": corroborated, "description": article_description}
    rank = policies[spec["kind_retrieval"].get("policy", "kind")]
    counters, groups, families = defaultdict(Counter), defaultdict(set), defaultdict(set)
    durations = []
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, selection in spec["panels"].items():
            rows, products = load_panel(selection, spec["sample_seed"], parse, engine, manifest, folder)
            segment = "dirtyinput" if "native_review" in selection else "golden_synthetic"
            for row in rows:
                if monotonic() >= args.deadline - 12:
                    raise TimeoutError("The matched shortlist replay did not reach every evaluation case")
                original = recorded.pop((panel, row["id"]))
                expected = row["expected"]
                if (original["group"], original["expected"]) != (row["group"], expected):
                    raise ValueError("The base or changed shortlist refers to another evaluation group")
                previous = original["candidates"]
                started = monotonic()
                updated, route = rank(index, products[row["id"]], previous)
                durations.append(monotonic() - started)
                current = counters[segment]
                current["records"] += 1
                current[route] += 1
                groups[segment].add(row["group"])
                if expected:
                    families[segment].add(family(expected))
                    current["eligible"] += 1
                    current["leaf_before"] += expected in previous
                    current["leaf_after"] += expected in updated
                    current["family_before"] += any(family(path) == family(expected) for path in previous)
                    current["family_after"] += any(family(path) == family(expected) for path in updated)
                    current["gained"] += expected in updated and expected not in previous
                    current["lost"] += expected in previous and expected not in updated
                output.write(json.dumps({
                    "panel": panel, "id": row["id"], "group": row["group"], "expected": expected,
                    "previous": previous, "challenger": updated, "route": route,
                }) + "\n")
    if recorded:
        raise ValueError("The replay omitted expected base decisions")
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Measured exact and family shortlist changes on matched development articles",
              "kind_retrieval": {"results": counters, "groups": {key: len(value) for key, value in groups.items()},
                                 "families": {key: len(value) for key, value in families.items()},
                                 "median_seconds": median(durations)}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progression, result)


if __name__ == "__main__":
    main()
