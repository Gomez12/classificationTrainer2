"""Find cross-supplier terminology for independent catalog review."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from io import TextIOWrapper
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from cross_source_sample_trial import exclusions
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from normalized_source_cache import stream_cache
from role_retrieval import words
from stratified_supplier_trial import source_path
from tabular_archive_sampling_trial import catalog_hints, normalize_label


def generic_phrase(name, brand):
    if len(name) > 64:
        return None
    tokens = words(name)
    if not 2 <= len(tokens) <= 5 or not all(token.isalpha() for token in tokens):
        return None
    manufacturer = set(words(brand))
    if manufacturer.intersection(tokens):
        return None
    return " ".join(tokens)


def choose_proposals(by_name, engine, spec, counts):
    proposals = []
    for phrase, support in by_name.items():
        families = Counter(leaf.rsplit("/", 1)[0] for leaf, _ in support)
        family, count = families.most_common(1)[0]
        if count < spec["minimum_groups"]:
            continue
        counts["phrases_with_group_support"] += 1
        if count / len(support) < spec["minimum_agreement"]:
            continue
        counts["phrases_with_family_consensus"] += 1
        selected = [(leaf, supplier) for leaf, supplier in support if leaf.startswith(family + "/")]
        independent_suppliers = len({supplier for _, supplier in selected})
        counts["phrases_supported_by_two_suppliers"] += independent_suppliers >= 2
        counts["phrases_supported_by_three_suppliers"] += independent_suppliers >= 3
        if independent_suppliers < spec["minimum_suppliers"]:
            continue
        suggested = Counter(leaf for leaf, _ in selected).most_common(3)
        names = [engine.catalog.nodes[path].get("nl-NL", "") for path, _ in suggested]
        names.append(engine.catalog.nodes[family].get("nl-NL", ""))
        if any(phrase == " ".join(words(label)) for label in names):
            counts["phrases_already_in_catalog"] += 1
            continue
        original = engine.search.retrieve(phrase, 8, "nl")
        proposals.append({
            "phrase": phrase, "family": family, "supporting_groups": count, "mapped_groups": len(support),
            "suppliers": independent_suppliers, "hinted_leaves": dict(suggested),
            "family_found_at_eight": any(leaf.startswith(family + "/") for leaf, _ in original),
        })
    return sorted(proposals, key=lambda row: (row["family_found_at_eight"], -row["suppliers"],
                                               -row["supporting_groups"], row["phrase"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    counts = Counter()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "metrics": {}, "catalog_alias_inventory": counts}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=memory)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    publish("Verifying the source, catalog and earlier group exclusions", True)
    source = source_path(receipt, spec["source"])
    source_fingerprint = receipt["source_profile"][source.name]["sha256"]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed catalog search changed")
    manifest = verify(bundle)
    package = "catalog_alias_inventory_runtime"
    reader(bundle, package)
    archives, table, ingest, classifier = [import_module(f"{package}.{module}") for module in
                                           ("supplier_archive", "tabular_supplier", "ingest", "classifier")]
    engine = classifier.Classifier(bundle, method="lexical-v2")
    engine.warm()
    if engine.catalog.version != spec["catalog_version"]:
        raise ValueError("The alias inventory must use the pinned catalog")
    hints = catalog_hints(engine.catalog, "nl-NL")
    history, identities, _ = exclusions(spec)
    blocked_hashes = set().union(*(groups for groups, _ in history.values()))
    blocked_locations = history.get(source.name, (set(), set()))[1]
    counterparts = set()
    for name, descriptor in spec["counterpart_caches"].items():
        with closing(stream_cache(descriptor, name, receipt["source_profile"][name]["sha256"],
                                  descriptor["parser_manifest_sha256"], ingest.Product)) as records:
            groups = {group for group, _ in records if available()}
        if len(groups) != descriptor["groups"] or not available():
            raise TimeoutError("A counterpart inventory could not be completed")
        counterparts.update(groups)

    representatives = {}
    blocked = set()
    with archives.supplier_member(source, {".txt", ".tsv"}) as member:
        if member is None:
            raise ValueError("The archive does not contain the expected supplier table member")
        with TextIOWrapper(member.open("rb"), encoding="utf-8-sig", newline="") as stream:
            headers = table.recognized_columns(stream)
            if not headers:
                raise ValueError("Expected a recognized supplier table header")
            columns = {name: index for index, name in enumerate(headers)}
            terms = [columns[key] for key in ("ArticleGroupID", "SupplierGLN", "ArticleName", "Brand",
                                               "SupplierArticleNumber", "ArticleID", "OwnArticleNumber")]
            labels = [columns[f"ClassificationLevel{depth}"] for depth in range(1, 5)]
            for index, line in enumerate(iter(lambda: stream.readline(table.MAX_ROW_CHARS + 1), ""), 2):
                if not available():
                    break
                row = table.split_row(line)
                if len(row) != len(headers) or not any(row):
                    continue
                counts["articles"] += 1
                group, supplier, name, brand, first, second, third = (row[column] for column in terms)
                location = f"row:{index}"
                if group and group not in counterparts and supplier and group not in blocked:
                    if (location in blocked_locations or (supplier, first or second or third) in identities
                            or sha256(group.encode()).hexdigest() in blocked_hashes):
                        blocked.add(group)
                        representatives.pop(group, None)
                    elif group not in representatives and (phrase := generic_phrase(name, brand)):
                        if leaf := hints.get(tuple(normalize_label(row[column]) for column in labels)):
                            representatives[group] = (phrase, leaf, supplier)
                if counts["articles"] % 20_000 == 0:
                    publish(f"Profiling cross-supplier terminology · {counts['articles']:,} articles")

    if counts["articles"] != receipt["source_profile"][source.name]["articles"]:
        result.update(status="partial", finished_at=now())
        publish("Saved an incomplete terminology inventory", True)
        return
    by_name = defaultdict(list)
    for phrase, leaf, supplier in representatives.values():
        by_name[phrase].append((leaf, supplier))
    counts.update(source_groups_considered=len(representatives), independently_excluded_groups=len(blocked),
                  normalized_phrases=len(by_name))
    proposals = choose_proposals(by_name, engine, spec, counts)
    if not available():
        result.update(status="partial", finished_at=now())
        publish("Saved the full source profile without alias proposals", True)
        return
    counts.update(proposals=len(proposals), proposals_without_family_hit=sum(not proposal["family_found_at_eight"]
                                                                              for proposal in proposals))
    path = folder / f"catalog-alias-proposals-{number:02}.json"
    write_json(path, {"catalog_version": engine.catalog.version, "catalog_sha256": manifest["catalog"]["sha256"],
                      "source_sha256": source_fingerprint, "status": "unverified_sampling_hints",
                      "proposals": proposals[:spec["proposal_limit"]]})
    result.update(status="measured", finished_at=now(),
                  private_alias_proposals={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})
    publish("Saved aggregated terminology proposals for independent review", True)


if __name__ == "__main__":
    main()
