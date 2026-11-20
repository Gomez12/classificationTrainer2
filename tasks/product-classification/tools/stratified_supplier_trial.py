"""Select independent native groups using supplier categories only to diversify the draw."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from supplier_annotation_trial import group_annotations


def source_path(receipt, name):
    if Path(name).name != name:
        raise ValueError("Invalid supplier filename")
    path = TASK / "input/DirtyInputData" / name
    if digest(path) != receipt["input_fingerprints"]["DirtyInputData/" + name]:
        raise ValueError("Supplier file differs from the prepared input")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    source = spec["source"]
    exclusion = spec["exclude_translations_of"]
    folder = args.spec.parent
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    stop = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    counts, selected = Counter(), {}
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "updated_at": now(), "metrics": {}, "stratified_sampling": {"counts": counts, "selected": selected},
              "device": "cpu"}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < stop

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    publish("Verifying archive hashes and the catalog for stratified sampling", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    package = "stratified_sample_runtime"
    reader(bundle, package)
    archives = import_module(f"{package}.supplier_archive")
    catalog = import_module(f"{package}.catalog").Catalog(bundle / manifest["catalog"]["path"])
    index = defaultdict(set)
    for leaf in catalog.leaves:
        index[leaf.rsplit("/", 1)[-1]].add(leaf)
    unique_leaves = {key: next(iter(values)) for key, values in index.items() if len(values) == 1}

    blocked = set()
    for item in spec["prior_reviews"]:
        name, fingerprint = item["file"], item["sha256"]
        path = TASK / "experiments/candidates/native" / name
        if Path(name).name != name or digest(path) != fingerprint:
            raise ValueError("Previously reviewed supplier groups differ from the pinned manifest")
        review = read_json(path)
        if review["source_name"] == source:
            blocked.update(row["group_sha256"] for row in review["records"].values() if row.get("group_sha256"))
    with archives.webshop_member(source_path(receipt, exclusion)) as archive:
        if archive is None:
            raise ValueError("Expected a supported translation-exclusion archive")
        for group, _, end, _ in group_annotations(archive[0], available):
            blocked.add(group)
            counts["translation_groups_read"] += 1
            counts["translation_articles_read"] = end
            if counts["translation_groups_read"] % 1000 == 0:
                publish(f"Reading translation exclusion groups · {counts['translation_groups_read']:,}")
    expected = receipt["source_profile"][exclusion]
    if (counts["translation_groups_read"], counts["translation_articles_read"]) != (expected["groups"], expected["articles"]):
        result.update(status="partial", finished_at=now())
        publish("Translation exclusions are incomplete; no cohort was selected", True)
        return

    strata = spec["strata"]
    selection = spec.get("family_selection", "diverse")
    if selection not in {"diverse", "article_volume"}:
        raise ValueError("Unknown product-family selection criterion")
    prefixes = {item["prefix"]: name for name, item in strata.items()}
    if len(prefixes) != len(strata) or any(not key.endswith("/") for key in prefixes):
        raise ValueError("Every stratum needs a unique catalog prefix")
    by_family = defaultdict(dict)
    family_articles = defaultdict(Counter)
    used_groups = set()
    seed = str(spec["sample_seed"]).encode()
    with archives.webshop_member(source_path(receipt, source)) as archive:
        if archive is None:
            raise ValueError("Expected a supported source archive")
        for group, first, end, annotations in group_annotations(archive[0], available):
            counts["source_groups_read"] += 1
            counts["source_articles_read"] = end
            if group in used_groups:
                raise ValueError("A source group appears twice")
            used_groups.add(group)
            if counts["source_groups_read"] % 1000 == 0:
                publish(f"Drawing independent annotated source groups · {counts['source_groups_read']:,}")
            if group in blocked or first > end:
                continue
            leaves = {unique_leaves[key] for key in annotations if key in unique_leaves}
            if len(leaves) != 1:
                continue
            leaf, = leaves
            if (name := next((stratum for prefix, stratum in prefixes.items() if leaf.startswith(prefix)), None)) is None:
                continue
            counts[name + "_eligible"] += 1
            family = leaf.rsplit("/", 1)[0]
            family_articles[name][family] += end - first + 1
            rank = sha256(seed + bytes.fromhex(group)).digest()
            buckets = by_family[name].setdefault(family, [])
            locator = first + int.from_bytes(rank[-8:], "big") % (end - first + 1)
            buckets.append((rank, locator, group))
    expected = receipt["source_profile"][source]
    complete = (counts["source_groups_read"], counts["source_articles_read"]) == (expected["groups"], expected["articles"])
    candidates = []
    for name, options in strata.items():
        quota = options["quota"]
        pools = by_family[name]
        if selection == "article_volume":
            ordered = sorted(pools, key=lambda family: (-family_articles[name][family], -len(pools[family]), family))
            chosen = ordered[:quota]
            draw = [(0, *min(pools[family])) for family in chosen]
            selected_volume = {"eligible_family_count": len(pools), "selected_family_count": len(chosen),
                               "eligible_articles": sum(family_articles[name].values()),
                               "selected_family_articles": sum(family_articles[name][family] for family in chosen),
                               "selected_family_groups": sum(len(pools[family]) for family in chosen)}
        else:
            buckets = [sorted(values) for values in pools.values()]
            candidates_by_rank = [(offset, *item) for bucket in buckets for offset, item in enumerate(bucket[:quota])]
            draw = sorted(candidates_by_rank)[:quota]
            selected_volume = {}
        selected[name] = {"groups": len(draw), "supplier_hint_families": sum(offset == 0 for offset, *_ in draw)}
        selected[name].update(selected_volume)
        candidates.extend({"stratum": name, "location": f"article:{locator}", "group_sha256": group}
                          for _, _, locator, group in draw)
        complete &= len(draw) == quota
    if complete:
        destination = folder / f"stratified-source-draw-{number:02}.json"
        description = ("Independent groups from families ranked by article volume. Supplier category hints choose "
                       "strata and sampling weights only." if selection == "article_volume"
                       else "Group-based sampling. Supplier categories nominate strata only and do not enter the references.")
        write_json(destination, {
            "source": source, "source_sha256": expected["sha256"], "source_counts": {"articles": expected["articles"],
                "groups": expected["groups"]}, "seed": spec["sample_seed"], "strata": strata,
            "selection": description,
            "articles": sorted(candidates, key=lambda item: int(item["location"].split(":")[1])),
        })
        result["private_source_draw"] = {"path": destination.relative_to(ROOT).as_posix(), "sha256": digest(destination)}
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the group-stratified source draw" if complete else "Source draw did not reach every quota", True)


if __name__ == "__main__":
    main()
