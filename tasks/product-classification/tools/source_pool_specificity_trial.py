"""Check whether literal training candidates explicitly identify the sold article."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import monotonic

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from source_pool_evidence_trial import fields, index, tokens


AUXILIARY_FIELDS = {"kind", "type produit", "type de produit", "product type",
                    "produktart", "artikeltype", "specificationheader", "description"}
CONNECTIVES = set("for fits with including and pour avec compatible und für mit voor met inclusief en".split())
GENERIC = set("tool tools equipment plans article product producten gereedschap materiaal materials "
              "accessoires accessoiresystemen toebehoren zubehör werkzeuge outillage norm standard".split())


def shares_stem(word, term):
    if word == term:
        return True
    first, second = sorted((word, term), key=len)
    return len(first) >= 5 and second.startswith(first) and second[len(first):] in {"s", "e", "en", "n", "es", "er"}


def parent_terms(nodes, leaf, alias_words):
    parent = nodes[leaf.rsplit("/", 1)[0]]
    return {word for label in parent.values() for word in tokens(label)
            if len(word) >= 4 and word.isalpha() and word not in GENERIC
            and not any(shares_stem(word, alias) for alias in alias_words)}


def head_match(title, phrases):
    head = tokens(title[:400])
    for width in range(min(len(head), 6), 1, -1):
        if (phrase := head[:width]) in phrases:
            return phrase, head[width:]
    return (), ()


def context_fields(evidence):
    for part in evidence.split(" | "):
        key, sep, val = part.partition(": ")
        if sep and key.casefold() in AUXILIARY_FIELDS:
            yield val[:450]


def rank_case(row, aliases, nodes):
    titles, details = fields(row["evidence"])
    leaf = row["leaf"]
    phrases = aliases[leaf]
    matches = [head_match(title, phrases) for title in titles]
    matches = [(phrase, rest) for phrase, rest in matches if phrase]
    if not matches:
        return "incidental_title"
    if row["route"] == "conflicting_details":
        return "conflicting_details"
    phrase, rest = sorted(matches, key=lambda pair: (bool(pair[1]), -len(pair[0])))[0]
    if rest and rest[0] in CONNECTIVES:
        return "subordinate_or_context"
    explicit = set().union(*(set(tokens(val)) for val in context_fields(row["evidence"])))
    parent = parent_terms(nodes, leaf, phrase)
    corroboration = any(shares_stem(word, term) for word in explicit for term in parent)
    if corroboration and row["route"] == "repeated_phrase":
        return "head_repeated_and_parent"
    if corroboration:
        return "head_and_parent"
    if not rest and row["route"] == "repeated_phrase":
        return "complete_title_and_repeated"
    if row["route"] == "repeated_phrase":
        return "head_and_repeated"
    if not rest:
        return "complete_title_only"
    return "head_only"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    run = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    original = next(item for item in progress["rounds"] if item["round"] == spec["evidence_scan_round"])
    candidate = original["source_pool_evidence"]["private_candidates"]
    source = ROOT / candidate["path"]
    if not source.resolve().is_relative_to(folder) or digest(source) != candidate["sha256"]:
        raise ValueError("Reviewed evidence scan has changed")
    catalog_file = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    with gzip.open(catalog_file, "rt", encoding="utf-8") as file:
        nodes = json.load(file)["nodes"]
    aliases = defaultdict(set)
    for phrase, leaf in index(nodes).items():
        aliases[leaf].add(phrase)
    totals, by_source, by_language, families = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    started = monotonic()
    output = folder / f"specific-evidence-{run:02}.jsonl.gz"
    with gzip.open(source, "rt", encoding="utf-8") as records, gzip.open(output, "xt", encoding="utf-8") as candidates:
        for line in records:
            if monotonic() >= args.deadline - 10:
                raise TimeoutError("Evidence review still has unprocessed candidate cases")
            row = json.loads(line)
            route = rank_case(row, aliases, nodes)
            for counts in (totals, by_source[row["source"]], by_language[row["language"]]):
                counts.update(("groups", route, f"{route}:{row['disposition']}"))
            families[route].add(row["leaf"].rsplit("/", 1)[0])
            candidates.write(json.dumps({**row, "specificity": route}, ensure_ascii=False) + "\n")
    result = {
        "round": run, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "completed",
        "phase": "Product identity evidence scored. Candidate labels require Teacher review.",
        "updated_at": now(), "device": "cpu", "release_eligible": False,
        "source_pool_evidence": {
            "counts": totals, "sources": by_source, "languages": by_language,
            "families": {key: len(items) for key, items in families.items()},
            "verified_labels": 0, "elapsed_seconds": round(monotonic() - started, 3),
            "private_candidates": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
        },
    }
    write_json(folder / f"result-{run:02}.json", result)
    page(report, progress, result)


if __name__ == "__main__":
    main()
