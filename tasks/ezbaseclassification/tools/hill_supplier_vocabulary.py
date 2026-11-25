"""Mine conservative source vocabulary from training-admissible supplier evidence."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, CaptionIndex, complete_small_sources, pool_records
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from hill_reference_roles import evidence_without_reference
from teacher import FOLDER, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def tokens(text, limit):
    return tuple(folding(COMPATIBILITY.split(text or "", maxsplit=1)[0]).split()[:limit])


def replacement(observed, canonical):
    """Extract one lexical difference where the two phrases agree otherwise."""
    if not 2 <= len(observed) <= 7 or not 2 <= len(canonical) <= 7:
        return None
    changes = [(a, b, c, d) for action, a, b, c, d in SequenceMatcher(None, observed, canonical, autojunk=False).get_opcodes()
               if action != "equal"]
    if len(changes) != 1:
        return None
    i, j, start, end = changes[0]
    left, right = observed[i:j], canonical[start:end]
    if not 1 <= len(left) <= 2 or not 1 <= len(right) <= 2 or any(
            len(token) <= 2 or not token.isalpha() for token in left + right):
        return None
    return " ".join(left), " ".join(right)


def anchor_description(index, description):
    lead = tokens(description, 10)
    for size in index.widths:
        hits = {part: index.lookup[part][0] for i in range(min(4, len(lead) - size + 1))
                if (part := lead[i:i + size]) in index.lookup}
        if hits:
            if len(hits) != 1:
                return None
            phrase, leaf = next(iter(hits.items()))
            return leaf, phrase
    return None


def expanded_titles(title, replacements):
    value = tokens(title, 25)
    rewritten, matches = list(value), []
    for index in range(len(value) - 1, -1, -1):
        for width in (2, 1):
            key = " ".join(value[index:index + width])
            if index + width > len(value) or index + width > len(rewritten) or key not in replacements:
                continue
            if any(position in matches for position in range(index, index + width)):
                continue
            matches.extend(range(index, index + width))
            rewritten[index:index + width] = replacements[key].split()
            break
    return " ".join(rewritten) if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    guard = read_json(ROOT / config["guard"])
    blocked = set(guard["blocked_leaves"])
    families = set(guard["family_ids"])
    index = CaptionIndex(catalog)
    excluded_text, excluded_titles = set(), set()
    for descriptor in config["protected"]:
        for row in normalized_rows(descriptor):
            excluded_text.add(training_evidence_key(row))
            name, _, _ = product_fields(row["evidence"])
            if phrase := tokens(name, 18):
                excluded_titles.add(phrase)

    votes, sources, anchored = defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    discovered, stats, samples = set(), Counter(), defaultdict(list)
    last = started
    for stream in (pool_records(config, progress), complete_small_sources(config, progress)):
        for source, group, product in stream:
            if monotonic() >= stop:
                raise TimeoutError("The fingerprinted vocabulary scan ran out of its bounded interval")
            key = (source, group)
            if key in discovered:
                raise ValueError("A supplier group was scanned twice")
            discovered.add(key)
            if product["reason"] or not product["product_id"]:
                continue
            evidence = evidence_without_reference(product["evidence"])
            title, description, _ = product_fields(evidence)
            phrase = tokens(title, 18)
            if not phrase or not description or phrase in excluded_titles:
                continue
            confirmation = anchor_description(index, description)
            if confirmation and confirmation[0] not in blocked and confirmation[0].rsplit("/", 1)[0] not in families:
                leaf, caption = confirmation
                title_anchor = index.match(f"Name: {title}")
                stats["admissible description anchors"] += 1
                if (title_anchor and title_anchor[0] != leaf) or training_evidence_key(product) in excluded_text:
                    stats["discordant or withheld evidence"] += 1
                    continue
                if candidate := replacement(phrase, caption):
                    variant, official = candidate
                    votes[variant][official] += 1
                    sources[candidate][source] += 1
                    anchored[candidate].add(leaf)
            if monotonic() - last >= 30:
                last = monotonic()
                update_current(phase=f"Audited local supplier terminology across {len(discovered):,} source groups",
                               hill_metrics={"source groups": len(discovered), "candidate wording differences": len(votes)}, device="cpu")
    if len(discovered) != config["expected_groups"]:
        raise ValueError("The ingested group inventory differs from the registered sample")
    aliases = {}
    for variant, counts in votes.items():
        official, support = counts.most_common(1)[0]
        origin = sources[variant, official]
        classes = anchored[variant, official]
        if support < config["minimum_groups"] or support < 0.95 * counts.total() or len(classes) < 2:
            continue
        if len(origin) < 2 and support < 2 * config["minimum_groups"]:
            continue
        aliases[variant] = {"canonical_phrase": official, "groups": support, "contrary_groups": counts.total() - support,
                            "distinct_admissible_leaves": len(classes), "distinct_sources": len(origin)}
    lex = ProductSearch(catalog)
    rewrite = {key: value["canonical_phrase"] for key, value in aliases.items()}
    panels = {}
    for name, descriptor in config["cohorts"].items():
        original = {row["id"]: row["menus"][descriptor["menu_key"]]
                    for row in normalized_rows(descriptor["menus"])}
        counts = defaultdict(Counter)
        reaches = defaultdict(set)
        trace = []
        for row in normalized_rows(descriptor["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("Independent vocabulary comparison did not finish")
            evidence, identity = row["evidence"], row["id"]
            title, description, traits = product_fields(evidence)
            augmented = expanded_titles(title, rewrite)
            base = original.pop(identity)
            extra = []
            if augmented:
                query = f"Name: {augmented} | Description: {description[:220]} | Details: {traits[:100]}"
                extra = [leaf for leaf, _ in lex.retrieve(query, 14, row["language"]) if leaf not in base][:2]
            menus = {"incumbent": base, "vocabulary_append": merge_menu(base, extra, width=10),
                     "vocabulary_reserve": merge_menu(base[:7], extra[:1], base)}
            expected = row["expected"]
            for key, menu in menus.items():
                record_measure(counts[key], menu, base, expected)
                if expected and expected in menu:
                    reaches[key].add(expected)
            if augmented and len(samples[name]) < 24:
                samples[name].append({"id": identity, "expected": expected, "title": title, "augmented": augmented, "extra": extra})
            trace.append({"id": identity, "menus": menus, "activated": augmented is not None})
        if original:
            raise ValueError("Some frozen menu records were not compared")
        panels[name] = {"counts": counts, "distinct_reached": {arm: len(paths) for arm, paths in reaches.items()},
                        "trace": persist(FOLDER / f"{config['id']}-{name}-menus.jsonl.gz", trace)}
    path = FOLDER / f"{config['id']}.json"
    report = {"source_groups": len(discovered), "source_stats": stats, "accepted_aliases": aliases,
              "most_common_rejected_or_kept": {name: dict(count) for name, count in sorted(votes.items(),
                                                            key=lambda item: -item[1].total())[:25]},
              "panels": panels, "examples": samples, "catalog": catalog.version, "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Audited {len(discovered):,} supplier groups and retained {len(aliases):,} corroborated aliases",
                   hill_metrics={"source groups": len(discovered), "corroborated lexical aliases": len(aliases)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
