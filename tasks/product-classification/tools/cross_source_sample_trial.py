"""Draw reproducible supplier group samples across multiple observed input formats."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from corroborated_article_role import CorroboratedArticleRole
from archive_group_trial import stream as archive_stream
from archive_trial import reader
from legacy_article_search import confirmed_sentences, exact_alias, normalized_legacy_fields
from explicit_variant_search import EXACT_LEAVES, ExplicitVariant
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from normalized_source_cache import stream_cache
from product_names import named_fields


LEGACY_SCOPE = {"confirmed_bits", "confirmed_drill_drivers", "confirmed_fluorescent", "other_described", "other_shapes"}


def legacy_confirmation_stratum(product):
    fields = normalized_legacy_fields(product.evidence)
    if not fields:
        return "other_shapes"
    title = fields["title"]
    alias = exact_alias(title, confirmed_sentences(title, fields["specification"]))
    if alias.startswith("bit "):
        return "confirmed_bits"
    if "boorschroefmachine" in alias:
        return "confirmed_drill_drivers"
    if alias == "fluorescentielamp tl":
        return "confirmed_fluorescent"
    return "other_described"


def title_key(product):
    titles, descriptions = named_fields(product.evidence)
    return tuple(sorted(titles or descriptions))


def source_records(path, kind, modules):
    archive, supplier, legacy, tabular = modules
    if kind == "ZIP-WebshopXML":
        yield from archive_stream(archive, supplier, path)
        return
    if kind == "XLSX" or kind == "xlsx":
        records = supplier.xlsx_records(path, lambda _: None)
    elif kind == "WebshopXML":
        records = supplier.xml_records(path, lambda _: None)
    elif kind == "legacy-WebShopXML":
        records = legacy.legacy_records(path)
    elif kind == "TSV":
        records = tabular.tabular_records(path, tabular.supplier_columns(path))
    elif kind == "ZIP-supplier-TSV":
        records = tabular.archived_tabular_records(path)
    else:
        raise ValueError(f"Unsupported profiled source format: {kind}")
    with closing(records):
        for record in records:
            yield record.group, record.product


def exclusions(spec):
    blocked, identities, inputs = {}, set(), {}
    for descriptor in spec["prior_reviews"]:
        name, checksum = descriptor["file"], descriptor["sha256"]
        path = TASK / "experiments/candidates/native" / name
        if Path(name).name != name or digest(path) != checksum:
            raise ValueError("A prior review manifest changed")
        review = read_json(path)
        source = review["source_name"]
        groups, locators = blocked.setdefault(source, (set(), set()))
        locators.update(review["records"])
        groups.update(row["group_sha256"] for row in review["records"].values() if row.get("group_sha256"))
        if snapshot := review.get("snapshot"):
            location = (ROOT / snapshot["path"]).resolve()
            if not location.is_relative_to(ROOT / ".artifacts") or digest(location) != snapshot["sha256"]:
                raise ValueError("A prior source sample fingerprint changed")
            inputs[source] = snapshot
            for article in read_json(location)["articles"]:
                subject = article["normalized"]
                identities.add((subject["supplier_id"], subject["product_id"]))
    return blocked, identities, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number = spec["round"]
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"])
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": "cpu", "cross_source_sampling": {}, "private_source_snapshots": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 18 and datetime.now(timezone.utc) < wall - timedelta(seconds=18)

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 9:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying sealed readers and previous source identities", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if (expected := spec["reference"].get("manifest_sha256")) and expected != fingerprint:
        raise ValueError("The selected sampling runtime changed")
    package = "cross_source_trial_runtime"
    reader(bundle, package)
    modules = [import_module(f"{package}.{name}") for name in
               ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    product_type = import_module(f"{package}.ingest").Product
    cached = None
    if cache := spec.get("normalized_source_cache"):
        location = (TASK / cache["manifest_path"]).resolve()
        if (not location.is_relative_to(TASK / "experiments/artifacts")
                or digest(location) != cache["manifest_sha256"]):
            raise ValueError("The previous normalized source inventory changed")
        cached = read_json(location)["artifacts"]
        if set(spec["sources"]) - cached.keys():
            raise ValueError("The normalized cache does not cover all selected sources")
    blocked, identities, prior_samples = exclusions(spec)
    scope_quotas = spec.get("legacy_scope_quotas")
    if scope_quotas and (len(spec["sources"]) != 1 or scope_quotas.keys() != LEGACY_SCOPE
                         or any(type(value) is not int or value < 1 for value in scope_quotas.values())):
        raise ValueError("A legacy confirmation draw requires positive quotas for all five distinct strata")
    variant_quotas = spec.get("explicit_variant_quotas")
    if variant_quotas and spec.get("corroborated_role_quotas"):
        raise ValueError("Choose one article role selection policy")
    role_quotas = variant_quotas or spec.get("corroborated_role_quotas")
    if role_quotas and (scope_quotas or len(spec["sources"]) != 1):
        raise ValueError("A role confirmation draw requires one distinct matching source")
    if role_quotas:
        catalog = import_module(f"{package}.catalog").Catalog(bundle / manifest["catalog"]["path"])
        evidence = ExplicitVariant(catalog) if variant_quotas else CorroboratedArticleRole(catalog)
        options = EXACT_LEAVES if variant_quotas else evidence.options
        role_paths = {leaf: name for name, leaf in options.items()}
        if role_quotas.keys() != options.keys() or any(
                type(value) is not int or value < 1 for value in role_quotas.values()):
            raise ValueError("Role confirmation requires valid quotas for all available positive scope roles")
    shared_groups = (set().union(*(groups for groups, _ in blocked.values()))
                     if spec.get("disjoint_across_sources") else set())
    selected_groups = set()
    selected_identities = set()
    for index, name in enumerate(spec["sources"], 1):
        if not available():
            break
        if Path(name).name != name:
            raise ValueError("Invalid supplied source filename")
        path = TASK / "input/DirtyInputData" / name
        known = receipt["source_profile"][name]
        if digest(path) != known["sha256"]:
            raise ValueError("Sampling input changed since preparation")
        blocked_groups, blocked_locations = blocked.get(name, (set(), set()))
        counts = Counter()
        languages = Counter()
        buckets = {}
        qualifications = {}
        visited, excluded = set(), set()
        previous_titles = set()
        row = {"counts": counts, "languages": languages, "format": known["format"], "complete": False}
        result["cross_source_sampling"][name] = row
        prefix = f"{spec['sample_seed']}:{name}:"
        if cached is not None:
            descriptor = cached[name]
            records = stream_cache(descriptor, name, known["sha256"], fingerprint, product_type)
            row["verified_cache_sha256"] = descriptor["sha256"]
        else:
            records = source_records(path, known["format"], modules)
        with closing(records):
            for group_id, product in records:
                if not available():
                    break
                counts["articles"] += 1
                group = sha256(group_id.encode()).hexdigest()
                visited.add(group)
                if group in blocked_groups or group in shared_groups or product.location in blocked_locations:
                    excluded.add(group)
                if (product.supplier_id, product.product_id) in identities:
                    excluded.add(group)
                if scope_quotas and group in excluded:
                    previous_titles.add(title_key(product))
                if group not in excluded and not product.reason and product.product_id and product.evidence:
                    role = None
                    if variant_quotas and evidence.might_apply(product.evidence):
                        role = role_paths.get(evidence.choose(product))
                        if role:
                            counts["qualified_articles"] += 1
                    rank = sha256((prefix + product.location).encode()).digest()
                    if (not variant_quotas or role) and (group not in buckets or rank < buckets[group][0]):
                        buckets[group] = (rank, product)
                        if role:
                            qualifications[group] = role
                languages[product.language] += 1
                if counts["articles"] % 3000 == 0:
                    counts["groups"] = len(visited)
                    publish(f"Reading supplier groups · {name} · {counts['articles']:,} articles")
        eligible = set(buckets) - excluded
        candidates = sorted(eligible, key=lambda group: sha256((prefix + group).encode()).digest())
        groups = []
        group_strata = {}
        offered, selected = Counter(), Counter()
        seen_titles = set(previous_titles)
        scope_finished = True
        for group in candidates:
            if not scope_quotas and not role_quotas and len(groups) >= spec["quota"]:
                break
            if role_quotas and not available():
                scope_finished = False
                break
            product = buckets[group][1]
            identity = product.supplier_id, product.product_id
            if spec.get("disjoint_across_sources") and (group in selected_groups or identity in selected_identities):
                continue
            if scope_quotas:
                stratum = legacy_confirmation_stratum(product)
                offered[stratum] += 1
                title = title_key(product)
                if not title or title in seen_titles or selected[stratum] >= scope_quotas[stratum]:
                    continue
                seen_titles.add(title)
                selected[stratum] += 1
            elif role_quotas:
                role = qualifications[group] if variant_quotas else role_paths.get(evidence.choose(product))
                if role is None:
                    continue
                offered[role] += 1
                title = title_key(product)
                if not title or title in seen_titles or selected[role] >= role_quotas[role]:
                    continue
                seen_titles.add(title)
                selected[role] += 1
                stratum = role if variant_quotas else "corroborated-role-source"
            else:
                stratum = name
            groups.append(group)
            group_strata[group] = stratum
            selected_groups.add(group)
            selected_identities.add(identity)
        counts["groups"] = len(visited)
        counts["excluded_groups"] = len(excluded)
        counts["eligible_groups"] = len(eligible)
        counts["selected_groups"] = len(groups)
        row["complete"] = (counts["articles"] == known["articles"] and counts["groups"] == known["groups"]
                           and scope_finished)
        if role_quotas:
            row["strata"] = {name: {"eligible_groups": offered[name], "selected_groups": selected[name], "quota": quota}
                             for name, quota in role_quotas.items()}
        if scope_quotas:
            row["strata"] = {stratum: {"eligible_groups": offered[stratum], "selected_groups": selected[stratum], "quota": quota}
                             for stratum, quota in scope_quotas.items()}
        destination = folder / f"cross-source-{number:02}-{index:02}.json"
        write_json(destination, {
            "source": name, "source_sha256": known["sha256"], "source_counts": counts,
            "normalized_with_release": manifest["release_id"], "manifest_sha256": fingerprint,
            "selection": {"seed": spec["sample_seed"], "quota": spec["quota"], "complete": row["complete"],
                          "prior_sample": prior_samples.get(name), "prior_review_fingerprints": spec["prior_reviews"],
                          "candidate_codes_masked": True,
                          **({("explicit_variant_quotas" if variant_quotas else "corroborated_role_quotas"): role_quotas,
                              "matched_groups_scanned": scope_finished}
                             if role_quotas else {}),
                          **({"legacy_scope_quotas": scope_quotas, "identical_prior_titles_excluded": True}
                             if scope_quotas else {}),
                          "disjoint_across_sources": bool(spec.get("disjoint_across_sources"))},
            "articles": [{"stratum": group_strata[group], "group_sha256": group, "normalized": asdict(buckets[group][1])}
                         for group in groups],
        })
        result["private_source_snapshots"][name] = {
            "path": destination.relative_to(ROOT).as_posix(), "sha256": digest(destination),
        }
        publish(f"Saved {len(groups)} disjoint review groups from {name}", True)
    complete = (len(result["cross_source_sampling"]) == len(spec["sources"]) and
                all(r["complete"] for r in result["cross_source_sampling"].values()))
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved sampled supplier groups for independent annotation", True)


if __name__ == "__main__":
    main()
