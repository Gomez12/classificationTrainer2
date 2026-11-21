"""Count explicit powered-tool evidence and draw independent supplier groups."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from io import StringIO, TextIOWrapper
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from cross_source_sample_trial import exclusions
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from machine_function_search import DRIVER, HAMMER, MachineFunctionSearch
from stratified_supplier_trial import source_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    prepared = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    stop = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    counts = Counter()
    result = {"round": number, "status": "running", "started_at": now(), "hypothesis": spec["hypothesis"],
              "device": "cpu", "metrics": {}, "powered_tool_scope": counts}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < stop

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    publish("Verifying the pinned input and exact tool evidence implementation", True)
    source = source_path(prepared, spec["source"])
    known = prepared["source_profile"][source.name]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The pinned article parser changed")
    runtime = "powered_tool_scope_runtime"
    reader(bundle, runtime)
    table = import_module(f"{runtime}.tabular_supplier")
    archives = import_module(f"{runtime}.supplier_archive")
    classifier = import_module(f"{runtime}.classifier").Classifier(bundle, method="lexical-v2")
    classifier.warm()
    selector = MachineFunctionSearch(classifier.catalog, classifier.search)
    history, identities, _ = exclusions(spec)
    excluded_groups, excluded_locs = history.get(source.name, (set(), set()))
    group_counts, qualified_groups, selected = set(), defaultdict(set), {}
    seed = str(spec["sample_seed"]).encode()
    with archives.supplier_member(source, {".txt", ".tsv"}) as member:
        if member is None:
            raise ValueError("Expected the bounded native supplier table")
        with TextIOWrapper(member.open("rb"), encoding="utf-8-sig", newline="") as stream:
            headers = table.recognized_columns(stream)
            name_column = headers.index("ArticleName")
            group_column = headers.index("ArticleGroupID")
            physical = 1
            while available() and (line := stream.readline(table.MAX_ROW_CHARS + 1)):
                physical += 1
                fields = table.split_row(line)
                if len(fields) != len(headers):
                    counts["malformed_or_blank"] += 1
                    continue
                counts["articles"] += 1
                location = f"row:{physical}"
                group = fields[group_column] or location
                group_counts.add(group)
                if counts["articles"] % 10000 == 0:
                    publish(f"Counting explicit sold tool functions · {counts['articles']:,}/{known['articles']:,}")
                if not (HAMMER.search(fields[name_column]) or DRIVER.search(fields[name_column])):
                    continue
                counts["named_scope_articles"] += 1
                record, = table.stream_records(StringIO(line), headers, member.name)
                product = replace(record.product, location=location)
                if product.reason or not product.product_id:
                    counts["invalid_scoped_inputs"] += 1
                    continue
                exact = selector.supported_leaf(product)
                if exact:
                    label = classifier.catalog.labels(exact, "nl-NL")
                    stratum = "articulated" if label[-1] == "Knikschroefmachine" else (
                        "battery" if label[1] == "Accu gereedschap" else "mains")
                else:
                    stratum = "nearby"
                counts[stratum] += 1
                qualified_groups[stratum].add(group)
                group_hash = sha256(group.encode()).hexdigest()
                if (group_hash in excluded_groups or location in excluded_locs
                        or (product.supplier_id, product.product_id) in identities):
                    counts["excluded_reviewed_articles"] += 1
                    continue
                rank = sha256(seed + group.encode() + location.encode()).digest()
                stored = selected.get(group)
                if stored is None or (stored[1] == "nearby" and exact) or (stored[1] == stratum and rank < stored[0]):
                    selected[group] = (rank, stratum, group_hash, product)
    counts["groups"] = len(group_counts)
    result["qualifying_groups_by_stratum"] = {key: len(groups) for key, groups in qualified_groups.items()}
    complete = counts["articles"] == known["articles"] and len(group_counts) == known["groups"]
    if complete:
        articles = []
        for stratum, capacity in spec["quotas"].items():
            options = sorted(row for row in selected.values() if row[1] == stratum)[:capacity]
            articles.extend({"stratum": stratum, "group_sha256": checksum, "normalized": asdict(product)}
                            for _, _, checksum, product in options)
        snapshot = folder / f"powered-tool-source-{number:02}.json"
        write_json(snapshot, {"source": source.name, "source_sha256": known["sha256"],
            "source_counts": dict(counts), "normalized_with_release": manifest["release_id"], "manifest_sha256": fingerprint,
            "selection": {"seed": spec["sample_seed"], "quotas": spec["quotas"], "candidate_codes_masked": True,
                          "method": "Physical function and near-neighbor group sampling"},
            "articles": sorted(articles, key=lambda row: int(row["normalized"]["location"].split(":")[-1]))})
        result["private_supplier_snapshot"] = {"path": snapshot.relative_to(ROOT).as_posix(), "sha256": digest(snapshot)}
        result["sample_selected"] = dict(Counter(row["stratum"] for row in articles))
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the scoped supplier inventory and blinded distinct-group draw", True)


if __name__ == "__main__":
    main()
