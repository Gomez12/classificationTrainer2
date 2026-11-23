"""Select disjoint training examples that exercise the pinned candidate search."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import random
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import ROOT, TASK, page
from native_review import registered_native_annotations
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch


AUTHOR = "teacher-authored-natural-training"


def family(row):
    return row.get("catalog_family") or (row["expected"].rsplit("/", 1)[0] if row.get("expected") else None)


def referenced_families(row):
    branches = set(row.get("catalog_families", []))
    if branch := family(row):
        branches.add(branch)
    return branches


def row_keys(row):
    return tuple(value for key in ("group", "evidence_key") if (value := row.get(key)))


def with_format(row):
    if row.get("format"):
        return row
    product = row["input"]
    if set(product) != {"Name", "Description", "Language", "ProductId"}:
        raise ValueError("An authored article has no recognized fixture format")
    return {**row, "format": "json",
            "input": {**product, "name": product["Name"], "description": product["Description"], "attributes": {}}}


def select_groups(rows, quotas, *, stratify_languages=False):
    chosen, consumed, keys = [], set(), set()
    for kind, quota in quotas.items():
        per_branch = defaultdict(list)
        for row in rows:
            if row["selection_scope"] == kind:
                branch = (family(row) or "unclassified").split("/", 1)[0]
                locale = row["language"].split("-", 1)[0] if stratify_languages else ""
                per_branch[branch, locale].append(row)
        counts = Counter()
        while sum(counts.values()) < quota and per_branch:
            for branch in list(per_branch):
                pending = per_branch[branch]
                while pending:
                    row = pending.pop()
                    parent, fingerprints = family(row), row_keys(row)
                    if parent not in consumed and not keys.intersection(fingerprints):
                        chosen.append(row)
                        if parent:
                            consumed.add(parent)
                        keys.update(fingerprints)
                        counts[branch] += 1
                        break
                if not pending:
                    del per_branch[branch]
                if sum(counts.values()) == quota:
                    break
    return chosen


def checked_parents(controls):
    supplied = controls.get("parents") or {controls["parent"]: controls["parent_sha256"]}
    sources, rows = {}, {}
    for name, fingerprint in supplied.items():
        source = TASK / "datasets/syntheticdata" / (identifier(name) + ".jsonl")
        if digest(source) != fingerprint:
            raise ValueError("A source corpus fingerprint changed")
        sources[source.relative_to(TASK).as_posix()] = fingerprint
        for supplied_row in read_jsonl(source):
            row = with_format(supplied_row)
            earlier = rows.get(row["id"])
            if earlier and (earlier["expected"], earlier["input"], row_keys(earlier),
                            referenced_families(earlier)) != (row["expected"], row["input"], row_keys(row),
                                                             referenced_families(row)):
                raise ValueError("Training corpora reuse an article ID with different evidence")
            rows.setdefault(row["id"], row)
    return sources, list(rows.values())


def authored_rows(catalog, descriptor, excluded):
    source = (TASK / descriptor["path"]).resolve()
    if not source.is_relative_to(TASK / "experiments/candidates") or digest(source) != descriptor["sha256"]:
        raise ValueError("The Teacher-authored training source has changed")
    lookup = defaultdict(list)
    for leaf in catalog.leaves:
        lookup[leaf.rsplit("/", 1)[1]].append(leaf)
    rows, families = [], set(excluded)
    with source.open(encoding="utf-8", newline="") as stream:
        for index, fields in enumerate(csv.reader(stream, delimiter="\t"), 1):
            code, locale, form, name, description, encoded, rationale = fields
            matches = lookup[code]
            attributes = json.loads(encoded)
            if (len(matches) != 1 or form not in {"json", "xml", "xlsx", "zip"}
                    or not all(value.strip() for value in (name, description, rationale))
                    or not isinstance(attributes, dict) or not all(isinstance(value, str) for value in attributes.values())):
                raise ValueError(f"Invalid authored training article at line {index}")
            leaf, = matches
            group = leaf.rsplit("/", 1)[0]
            if group in families or locale not in catalog.nodes[leaf]:
                raise ValueError(f"Authored line {index} overlaps a registered group or has no official locale")
            families.add(group)
            evidence = {"name": name, "description": description, "attributes": attributes}
            product_id = f"SYN-{identifier(descriptor['id']).upper()}-{index:03}"
            key = sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
            rows.append({
                "id": product_id, "group": group, "catalog_family": group, "format": form, "language": locale,
                "segment": catalog.nodes[group.split("/", 1)[0]]["nl-NL"], "source_profile": AUTHOR,
                "expected": leaf, "label_status": "synthetic", "evidence_case": "authored_product_role",
                "evidence_key": key, "rationale": rationale,
                "input": {"ProductId": product_id, "Language": locale, **evidence},
            })
    if len(rows) != descriptor["count"] or len({row["evidence_key"] for row in rows}) != len(rows):
        raise ValueError("Expected unique authored records for the sealed training source")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "device": "cpu", "metrics": {}, "synthetic_inventory": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 8:
            return
        last = monotonic()
        memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        current.update(phase=phase, updated_at=now(), peak_process_rss_bytes=memory)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Checking the sealed parser and evaluation exclusions", True)
    controls = spec["training_selection"]
    sources, parent = checked_parents(controls)
    held = []
    for relative, fingerprint in controls["evaluations"].items():
        path = (TASK / relative).resolve()
        if not path.is_relative_to(TASK) or digest(path) != fingerprint:
            raise ValueError("An evaluation partition differs from its fingerprint")
        held.extend(read_json(path)["records"].values() if path.suffix == ".json" else read_jsonl(path))
    held.extend(registered_native_annotations(TASK))
    reserved_families = {branch for row in held for branch in referenced_families(row)}
    reserved_keys = {key for row in held for key in row_keys(row)}
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The parser or ranking runtime changed")
    package = "shortlisted_training_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, method="lexical-v2")
    classifier.warm()
    if classifier.catalog.version != spec["catalog_version"]:
        raise ValueError("Training must use the pinned official catalog")
    new_authored = []
    if authored := controls.get("authored"):
        occupied = reserved_families | {group for row in parent for group in referenced_families(row)}
        new_authored = authored_rows(classifier.catalog, authored, occupied)
        sources[authored["path"]] = authored["sha256"]
    parent.extend(new_authored)
    usable = [row for row in parent
              if row["label_status"] == "synthetic" and not referenced_families(row) & reserved_families
              and not reserved_keys.intersection(row_keys(row))]
    random.Random(spec["sample_seed"]).shuffle(usable)
    ranking = controls.get("ranking", "sealed_xml")
    if ranking in {"sealed_machine", "sealed_role"}:
        search_type = import_module(f"{package}.machine_function_search").MachineFunctionSearch
        search = search_type(classifier.catalog, classifier.search)
        if ranking == "sealed_role":
            search = RoleExpansionSearch(classifier.catalog, classifier.search, ROLE_REPLACEMENT_MODE).attach(search)
    elif ranking == "sealed_xml":
        search_type = import_module(f"{package}.xml_context_search").XMLContextSearch
        search = search_type(classifier.search, "xml_rank_article_fields")
    else:
        raise ValueError("Unrecognized audited shortlist ranking")
    with TemporaryDirectory(dir=folder) as temporary:
        products = supplier_products(usable, Path(temporary), parse)
    counts, supported = Counter(), []
    for row in usable:
        if not available():
            current.update(status="partial", finished_at=now())
            publish("Saved incomplete training corpus audit", True)
            return
        product = products[row["id"]]
        expected = row["expected"]
        if expected and expected not in classifier.catalog.nodes:
            raise ValueError("A synthetic label is outside the pinned catalog")
        ranked = [leaf for leaf, _ in search.retrieve_product(product, classifier.config["hybrid_limit"])]
        counts["parsed"] += 1
        if len(ranked) >= 2 and (expected is None or expected in ranked):
            positive = "authored_positive" if row.get("source_profile") == AUTHOR else "catalog_positive"
            scope = positive if expected else "insufficient"
            if expected and "hard_positive" in controls["quotas"]:
                practical_competitors = sum(leaf.rsplit("/", 1)[0] == expected.rsplit("/", 1)[0] for leaf in ranked)
                if ranked.index(expected) >= 2 or practical_competitors >= 3:
                    scope = "hard_positive"
            supported.append({**row, "selection_scope": scope})
            counts[scope] += 1
            if expected and ranked.index(expected) >= 4:
                counts["positive_in_tail"] += 1
        publish(f"Auditing original candidate availability · {counts['parsed']}/{len(usable)}")
    chosen = select_groups(supported, controls["quotas"], stratify_languages=controls.get("stratify_languages", False))
    validate_split_groups({"train": chosen, "evaluation": held}, row_keys)
    families = {entry for row in chosen if (entry := family(row))}
    if {branch for row in chosen for branch in referenced_families(row)} & reserved_families:
        raise ValueError("Selected training cases overlap an evaluation family")
    selected = Counter(row["selection_scope"] for row in chosen)
    quotas_reached = all(selected[kind] == target for kind, target in controls["quotas"].items())
    minimums = controls.get("minimums")
    complete = (quotas_reached if minimums is None else
                len(chosen) >= minimums["records"] and
                all(selected[kind] >= count for kind, count in minimums["scopes"].items()))
    inventory = {
        "records": len(chosen), "positives": sum(row["expected"] is not None for row in chosen),
        "groups": len({row["group"] for row in chosen}), "families": len(families),
        "branches": len({entry.split("/", 1)[0] for entry in families}),
        "verified_parsing": len(chosen),
        "formats": dict(Counter(row["format"] for row in chosen)),
        "languages": dict(Counter(row["language"] for row in chosen)),
        "selected": dict(selected), "source_audit": dict(counts),
        "quota_targets_reached": quotas_reached,
        "authored_records": sum(row.get("source_profile") == AUTHOR for row in chosen),
        "excluded_evaluation_families": len(reserved_families), "excluded_parent_records": len(parent) - len(usable),
    }
    if new_authored:
        authored_ids = {row["id"] for row in new_authored}
        offered_ids = {row["id"] for row in supported}
        inventory["new_author_cases"] = {
            "submitted": len(new_authored), "selected": sum(row["id"] in authored_ids for row in chosen),
            "not_offered": [row["id"] for row in new_authored if row["id"] not in offered_ids],
        }
    if complete:
        name = identifier(controls["dataset_id"])
        path = folder / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as output:
            for row in chosen:
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        metadata = path.with_suffix(".manifest.json")
        origins = {"parents": sources}
        if len(sources) == 1:
            (name, fingerprint), = sources.items()
            origins.update(parent=name, parent_sha256=fingerprint)
        write_json(metadata, {
            **inventory, "dataset_id": name, "split": "train", "version": "1.0.0", "sha256": digest(path),
            "catalog_version": classifier.catalog.version, "catalog_sha256": manifest["catalog"]["sha256"],
            **origins,
            "origin_session": spec["session"], "origin_round": number, "seed": spec["sample_seed"],
            "parser_manifest_sha256": spec["reference"]["manifest_sha256"], "ranking": ranking,
            "description": "Audited synthetic records with supported or genuinely insufficient option sets.",
            "source_policy": "Fictional synthetic data. Evaluation group, evidence and catalog families excluded.",
        })
        inventory.update(path=path.relative_to(ROOT).as_posix(), sha256=digest(path), manifest_sha256=digest(metadata))
    current["synthetic_inventory"]["train"] = inventory
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the audited option-ranking training split", True)


if __name__ == "__main__":
    main()
