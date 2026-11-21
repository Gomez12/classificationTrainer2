"""Draw blinded product groups from a supplier table archive for independent review."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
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
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from normalized_source_cache import stream_cache
from stratified_supplier_trial import source_path


def normalize_label(value):
    return " ".join(value.casefold().split())


def catalog_hints(catalog, language):
    paths = defaultdict(list)
    for leaf in catalog.leaves:
        labels = catalog.labels(leaf, language)
        if len(labels) == 4 and all(labels):
            paths[tuple(map(normalize_label, labels))].append(leaf)
    return {labels: leaves[0] for labels, leaves in paths.items() if len(leaves) == 1}


def draw_rows(source, archives, table, hints, spec, counterparts, blocked_groups, blocked_locators,
              blocked_identities, available, note):
    counters = Counter()
    groups, overlap, samples = set(), defaultdict(set), {}
    seed = str(spec["sample_seed"]).encode()
    excluded_families = set(spec.get("exclude_hint_families", ()))
    role_terms = {tuple(term.casefold().split()): role
                  for role, terms in spec.get("article_forms", {}).items() for term in terms}
    role_depths = sorted({len(phrase) for phrase in role_terms}, reverse=True)
    max_role_depth = max(role_depths, default=0)
    with archives.supplier_member(source, {".txt", ".tsv"}) as member:
        if member is None:
            raise ValueError("The supplier table must have one bounded archive member")
        with TextIOWrapper(member.open("rb"), encoding="utf-8-sig", newline="") as stream:
            headers = table.recognized_columns(stream)
            if not headers:
                raise ValueError("Expected a recognized supplier table header")
            columns = {name: index for index, name in enumerate(headers)}
            hints_columns = [columns[f"ClassificationLevel{i}"] for i in range(1, 5)]
            group_column = columns["ArticleGroupID"]
            supplier_column = columns["SupplierGLN"]
            title_column = columns["ArticleName"] if role_terms else None
            product_columns = [columns[name] for name in ("SupplierArticleNumber", "ArticleID", "OwnArticleNumber")]
            for sequence in range(2, spec["article_count"] + 3):
                if not available():
                    break
                if not (line := stream.readline(table.MAX_ROW_CHARS + 1)):
                    break
                cells = table.split_row(line)
                if not any(cells):
                    counters["blank_rows"] += 1
                    continue
                if len(cells) != len(headers):
                    counters["malformed_rows"] += 1
                    continue
                counters["articles"] += 1
                loc = f"row:{sequence}"
                group = cells[group_column] or loc
                if group not in groups:
                    for name, keys in counterparts.items():
                        if group in keys:
                            overlap[name].add(group)
                groups.add(group)
                if counters["articles"] % 10000 == 0:
                    note(counters, len(groups))
                if any(group in keys for keys in counterparts.values()):
                    continue
                group_hash = sha256(group.encode()).hexdigest()
                product = next((cells[index].strip() for index in product_columns if cells[index].strip()), "")
                supplier = cells[supplier_column].strip() or None
                if group_hash in blocked_groups or loc in blocked_locators or (supplier, product) in blocked_identities:
                    blocked_groups.add(group_hash)
                    samples.pop(group_hash, None)
                    continue
                row_hints = tuple(normalize_label(cells[index]) for index in hints_columns)
                if not (leaf := hints.get(row_hints)):
                    counters["unmatched_hint_articles"] += 1
                    continue
                counters["mapped_hint_articles"] += 1
                branch = leaf.split("/", 1)[0]
                if title_column is not None:
                    leading = tuple(term.rstrip(",;:/") for term in
                                    cells[title_column].casefold().split(maxsplit=max_role_depth)[:max_role_depth])
                    branch = next((role_terms[leading[:depth]] for depth in role_depths
                                   if depth <= len(leading) and leading[:depth] in role_terms), "")
                family = leaf.rsplit("/", 1)[0]
                if branch not in spec["quotas"] or family in excluded_families or not product:
                    continue
                rank = sha256(seed + group_hash.encode() + loc.encode()).digest()
                if group_hash not in samples or rank < samples[group_hash][0]:
                    samples[group_hash] = (rank, loc, family, branch)
    counters["groups"] = len(groups)
    overlapping = set().union(*overlap.values())
    counters["groups_in_counterpart_archives"] = len(overlapping)
    counters["groups_outside_counterpart_archives"] = len(groups - overlapping)
    return counters, overlap, samples


def choose_groups(samples, quotas):
    families = defaultdict(lambda: defaultdict(list))
    for group_hash, (rank, loc, family, branch) in samples.items():
        families[branch][family].append((rank, loc, group_hash))
    selected = {}
    summaries = {}
    for branch, quota in quotas.items():
        pools = families[branch]
        ranked = sorted((offset, rank, loc, group_hash)
                        for pool in pools.values() for offset, (rank, loc, group_hash) in enumerate(sorted(pool)[:quota]))
        choices = ranked[:quota]
        selected.update({loc: (branch, group_hash) for _, _, loc, group_hash in choices})
        summaries[branch] = {
            "eligible_groups": sum(len(pool) for pool in pools.values()),
            "eligible_hint_families": len(pools),
            "selected_groups": len(choices),
            "selected_hint_families": sum(offset == 0 for offset, *_ in choices),
            "requested": quota,
        }
    return selected, summaries


class SelectedTableRows:
    """Keep physical row positions while only exposing selected cells to the parser."""

    def __init__(self, stream, locations):
        self.stream = stream
        self.rows = {int(location.removeprefix("row:")) for location in locations}
        self.number = 1

    def readline(self, maximum):
        line = self.stream.readline(maximum)
        if not line:
            return line
        self.number += 1
        if len(line) == maximum:
            raise ValueError("Supplier row exceeds the supported length")
        return line if self.number in self.rows else "\n"


def selected_records(source, archives, table, selected):
    with archives.supplier_member(source, {".txt", ".tsv"}) as member:
        if member is None:
            raise ValueError("The selected supplier archive is no longer readable")
        with TextIOWrapper(member.open("rb"), encoding="utf-8-sig", newline="") as stream:
            headers = table.recognized_columns(stream)
            if not headers:
                raise ValueError("The supplier table header changed after selection")
            yield from table.stream_records(SelectedTableRows(stream, selected), headers, member.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number, session = spec["round"], spec["session"]
    progress = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{session}-start.json")
    destination = TASK / "deliverables/CurrentState" / f"session-{session}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": "cpu", "tabular_archive_sampling": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() < last + 10:
            return
        last = monotonic()
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(destination, progress, result)

    publish("Verifying the streamed table and translation exclusions", True)
    source = source_path(receipt, spec["source"])
    known = receipt["source_profile"][source.name]
    if known["articles"] != spec["article_count"]:
        raise ValueError("The row count differs from preparation")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    bundle_sha256 = digest(bundle / "manifest.json")
    if bundle_sha256 != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sampling parser differs from its registered bundle")
    package = "tabular_group_sampling_runtime"
    reader(bundle, package)
    archives, table, catalog_module, ingest = [
        import_module(f"{package}.{name}") for name in ("supplier_archive", "tabular_supplier", "catalog", "ingest")
    ]
    catalog = catalog_module.Catalog(bundle / manifest["catalog"]["path"])
    hints = catalog_hints(catalog, spec["hint_language"])
    if (forms := spec.get("article_forms")) is not None:
        phrases = [tuple(term.casefold().split()) for terms in forms.values() for term in terms]
        if (forms.keys() != spec["quotas"].keys() or any(not terms for terms in forms.values())
                or len(set(phrases)) != len(phrases) or any(not 1 <= len(phrase) <= 3 for phrase in phrases)):
            raise ValueError("A scoped sample requires unique title terms for each quota")
    elif not set(spec["quotas"]) <= set(catalog.nodes):
        raise ValueError("A requested stratum is outside the catalog")
    history, identities, _ = exclusions(spec)
    previous_groups = set().union(*(groups for groups, _ in history.values()))
    blocked_locations = history.get(source.name, (set(), set()))[1]
    counterparts = {}
    for name, descriptor in spec["counterpart_caches"].items():
        prior_hash = receipt["source_profile"][name]["sha256"]
        publish(f"Checking groups in the pinned counterpart stream · {name}", True)
        with closing(stream_cache(descriptor, name, prior_hash, descriptor["parser_manifest_sha256"], ingest.Product)) as records:
            keys = {group for group, _ in records if available()}
        if len(keys) != descriptor["groups"] or not available():
            result.update(status="partial", finished_at=now())
            publish("A counterpart group inventory could not be completed", True)
            return
        counterparts[name] = keys

    def note(counts, groups):
        result["tabular_archive_sampling"]["counts"] = {**counts, "groups": groups}
        publish(f"Sampling article groups from supplier table · {counts['articles']:,} articles")

    counts, overlap, samples = draw_rows(source, archives, table, hints, spec, counterparts, previous_groups,
                                        blocked_locations, identities, available, note)
    selected, summaries = choose_groups(samples, spec["quotas"])
    stats = result["tabular_archive_sampling"]
    stats.update(counts=dict(counts), selected=summaries, counterpart_overlap={name: len(keys) for name, keys in overlap.items()})
    articles = []
    if (counts["articles"], counts["groups"]) == (known["articles"], known["groups"]) and selected:
        publish(f"Materializing {len(selected)} blinded groups with the sealed parser", True)
        materialize = (selected_records(source, archives, table, selected) if spec.get("selective_materialization")
                       else table.archived_tabular_records(source))
        with closing(materialize) as products:
            for index, item in enumerate(products, 1):
                if not available() or len(articles) == len(selected):
                    break
                product = item.product
                if product.location in selected:
                    branch, group_hash = selected[product.location]
                    if sha256(item.group.encode()).hexdigest() != group_hash or not product.product_id or product.reason:
                        raise ValueError("Selected row differs from the sealed product record")
                    articles.append({"stratum": branch, "group_sha256": group_hash, "normalized": asdict(product)})
                if index % 15000 == 0:
                    publish(f"Reading selected articles · {len(articles)} of {len(selected)}")
    complete = len(articles) == len(selected) and bool(articles)
    if complete:
        if reference := spec.get("reference_sample"):
            path = (ROOT / reference["path"]).resolve()
            if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != reference["sha256"]:
                raise ValueError("The prior exact reference sample changed")
            prior = read_json(path)
            if (prior["source"], prior["source_sha256"], prior["normalized_with_release"],
                    prior["manifest_sha256"], prior["articles"], prior["source_counts"]) != (
                    source.name, known["sha256"], manifest["release_id"], bundle_sha256, articles, dict(counts)):
                raise ValueError("Selective materialization changed evidence, group or source identity")
            stats["identical_to_prior_normalization"] = len(articles)
        snapshot_path = folder / f"dutch-source-sample-{number:02}.json"
        write_json(snapshot_path, {
            "source": source.name, "source_sha256": known["sha256"], "source_counts": dict(counts),
            "normalized_with_release": manifest["release_id"], "manifest_sha256": bundle_sha256,
            "selection": {"seed": spec["sample_seed"], "quotas": spec["quotas"], "candidate_codes_masked": True,
                          **({"article_forms": forms} if forms else {}),
                          "source_annotations": "Used exclusively as broad catalog stratum hints",
                          "counterpart_policy": "Exact source-group IDs and earlier review groups excluded",
                          "excluded_hint_families": len(spec.get("exclude_hint_families", ())),
                          "prior_reviews": spec["prior_reviews"]},
            "articles": articles,
        })
        result["private_supplier_snapshot"] = {"path": snapshot_path.relative_to(ROOT).as_posix(), "sha256": digest(snapshot_path)}
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved independently sampled table groups" if complete else "Table group sampling was incomplete", True)


if __name__ == "__main__":
    main()
