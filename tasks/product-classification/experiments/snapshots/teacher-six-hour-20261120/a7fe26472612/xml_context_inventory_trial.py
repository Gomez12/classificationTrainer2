"""Measure article-specific and numbered group evidence in supplier XML archives."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import heapq
from importlib import import_module
from itertools import islice
from pathlib import Path
import re
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from cross_source_sample_trial import exclusions, source_records
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from normalized_source_cache import stream_cache
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from sample_variant_eligibility import verified_source


NUMBERED_SPECIFICATION = re.compile(r"specification [0-9]+\Z")
WORDS = re.compile(r"[^\W\d_]+")
METADATA = {"brand", "kind", "type", "suppliername"}


def words(text):
    return {word for word in WORDS.findall(text.casefold()) if len(word) > 2}


def evidence_structure(evidence):
    group, article = set(), set()
    numbered, properties = 0, 0
    for piece in evidence.split(" | "):
        name, separator, body = piece.partition(": ")
        if not separator or not body:
            continue
        name = name.casefold().strip()
        if NUMBERED_SPECIFICATION.fullmatch(name):
            numbered += 1
        elif name in TITLE_FIELDS:
            group.update(words(body))
        elif name in DESCRIPTION_FIELDS:
            article.update(words(body))
        elif name not in METADATA:
            properties += 1
    distinct = len(article) >= 4 and len(article - group) >= 2
    return numbered, bool(article), distinct, properties


def function_signature(path, names):
    functions = ast.parse(path.read_text(encoding="utf-8")).body
    return {node.name: ast.dump(node) for node in functions if isinstance(node, ast.FunctionDef) and node.name in names}


def prior_parser(cache_fingerprint, new_bundle):
    parent = new_bundle.parent
    for candidate in sorted(parent.glob("*/manifest.json")):
        if digest(candidate) != cache_fingerprint:
            continue
        root = candidate.parent
        verify(root)
        names = ("supplier_adapters.py", "ingest.py")
        if any(digest(root / "runtime" / name) != digest(new_bundle / "runtime" / name) for name in names):
            raise ValueError("The source cache uses a different XML normalizer")
        selected = {"archived_products", "archive_language"}
        before = function_signature(root / "runtime/supplier_archive.py", selected)
        after = function_signature(new_bundle / "runtime/supplier_archive.py", selected)
        if before.keys() != selected or before != after:
            raise ValueError("The source cache uses different normalized archive or language handling")
        return root.name
    raise FileNotFoundError("The pinned archive cache parser is unavailable")


def keep_candidate(reservoir, maximum, seed, group_hash, product, stratum):
    priority = int(sha256(f"{seed}:{group_hash}".encode()).hexdigest(), 16)
    candidate = (-priority, group_hash, product, stratum)
    if len(reservoir) < maximum:
        heapq.heappush(reservoir, candidate)
    elif candidate > reservoir[0]:
        heapq.heapreplace(reservoir, candidate)


def choose_sample(heaps, count, group_log, identity_log):
    chosen = []
    quotas = Counter()
    for _, fingerprint, product, stratum in sorted((item for heap in heaps.values() for item in heap), reverse=True):
        identity = product.supplier_id, product.product_id
        if quotas[stratum] >= count // 2 or fingerprint in group_log or identity in identity_log:
            continue
        group_log.add(fingerprint)
        identity_log.add(identity)
        quotas[stratum] += 1
        chosen.append({"group_sha256": fingerprint, "normalized": asdict(product), "stratum": stratum,
                       "source_label": "masked"})
    return chosen, dict(quotas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": "cpu", "xml_profiles": {}, "private_source_snapshots": {}}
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
        page(report, session, result)

    publish("Checking cache and current XML reader fingerprints", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The current article-context package changed")
    file = (TASK / spec["cache"]["path"]).resolve()
    if not file.is_relative_to(TASK.resolve()) or digest(file) != spec["cache"]["sha256"]:
        raise ValueError("Pinned normalized source cache inventory changed")
    caches = read_json(file)["artifacts"]
    package = "xml_context_inventory_runtime"
    reader(bundle, package)
    modules = [import_module(f"{package}.{name}") for name in
               ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    product_type = import_module(f"{package}.ingest").Product
    blocked, identities, _ = exclusions(spec)
    used_groups = set().union(*(value[0] for value in blocked.values()))
    used_identities = set(identities)
    for name in spec["sources"]:
        if not available():
            break
        raw, known = verified_source(session, name)
        cache = caches[name]
        cache_fingerprint = cache["parser_manifest_sha256"]
        old_reader = prior_parser(cache_fingerprint, bundle)
        target = spec["prefix_records"]
        with closing(source_records(raw, known["format"], modules)) as stream:
            prefix = list(islice(stream, target))
        counts = Counter()
        groups, suitable, observed = set(), set(), set()
        heaps = defaultdict(list)
        blocked_locators = blocked.get(name, (set(), set()))[1]
        stats = result["xml_profiles"][name] = {"complete": False, "prefix_target": target, "cache_release": old_reader}
        scan = stream_cache(cache, name, known["sha256"], cache_fingerprint, product_type)
        with closing(scan) as records:
            for group, product in records:
                if not available():
                    break
                line = counts["articles"]
                if line < target:
                    raw_group, raw_product = prefix[line]
                    if (group, asdict(product)) != (raw_group, asdict(raw_product)):
                        raise ValueError("The current parser differs from the frozen normalized prefix")
                counts["articles"] += 1
                groups.add(group)
                if "Specification " in product.evidence:
                    numbered, description, distinct, properties = evidence_structure(product.evidence)
                    counts["numbered_group_context"] += bool(numbered)
                    counts["numbered_with_article_description"] += bool(numbered and description)
                    if numbered and distinct and not product.reason and product.product_id:
                        counts["numbered_with_distinct_article_description"] += 1
                        counts["eligible_with_properties"] += bool(properties)
                        suitable.add(group)
                        group_hash = sha256(group.encode()).hexdigest()
                        identity = product.supplier_id, product.product_id
                        if (group not in observed and group_hash not in used_groups and identity not in used_identities
                                and product.location not in blocked_locators):
                            observed.add(group)
                            kind = "with_article_properties" if properties else "description_only"
                            keep_candidate(heaps[kind], spec["sample_per_source"] * 3,
                                           spec["sample_seed"], group_hash, product, kind)
                if counts["articles"] % 10000 == 0:
                    stats.update(counts=dict(counts), groups=len(groups), structurally_eligible_groups=len(suitable))
                    publish(f"Profiling numbered XML evidence · {name} · {counts['articles']:,} articles")
        stats.update(counts=dict(counts), groups=len(groups), structurally_eligible_groups=len(suitable),
                     checked_prefix=min(target, counts["articles"]))
        if (counts["articles"], len(groups)) != (known["articles"], known["groups"]):
            break
        selected, strata = choose_sample(heaps, spec["sample_per_source"], used_groups, used_identities)
        output = folder / f"xml-context-source-{number:02}-{len(result['xml_profiles'])}.json"
        write_json(output, {"source": name, "source_sha256": known["sha256"], "parser_manifest_sha256": fingerprint,
                            "retrieval_seed": spec["sample_seed"], "articles": selected})
        result["private_source_snapshots"][name] = {
            "path": output.relative_to(ROOT).as_posix(), "sha256": digest(output),
            "records": len(selected), "strata": strata,
        }
        stats["complete"] = True
        publish(f"Saved the verified group evidence and sample · {name}", True)
    complete = len(result["xml_profiles"]) == len(spec["sources"]) and all(
        stats["complete"] for stats in result["xml_profiles"].values())
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved XML provenance measurements and masked source samples", True)


if __name__ == "__main__":
    main()
