"""Audit independent product-role reversals before supervised model fitting."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from native_review import registered_native_annotations
from shortlisted_training_trial import referenced_families, row_keys


def paired_roles(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["expected"]:
            grouped[row["group"]].append(row)
    for examples in grouped.values():
        roles = {row["evidence_case"]: row for row in examples}
        if len(examples) != 2 or set(roles) != {"title_role", "description_role"}:
            raise ValueError("A synthetic role group requires two recognized positive evidence cases")
        title, description = roles["title_role"], roles["description_role"]
        first, second = title["expected"], description["expected"]
        families = {first.rsplit("/", 1)[0], second.rsplit("/", 1)[0]}
        if (len(families) != 2 or set(title["catalog_families"]) != families
                or set(description["catalog_families"]) != families
                or title["language"] != description["language"]
                or title["evidence_key"] == description["evidence_key"]):
            raise ValueError("The two role examples must reverse distinct products in the same locale")
        yield title, description, families


def corpus(descriptor, directory):
    path = directory / (identifier(descriptor["id"]) + ".jsonl")
    if digest(path) != descriptor["sha256"]:
        raise ValueError("The registered role corpus fingerprint changed")
    rows = list(read_jsonl(path))
    if len(rows) != descriptor["records"] or any(row["label_status"] != "synthetic" for row in rows):
        raise ValueError("The registered role corpus is incomplete or has unexpected provenance")
    return rows


def common_options(first, second, targets, width):
    """Keep both supplied roles and choose plausible distractors from either article."""
    inverse_rank = Counter()
    for ranked in (first, second):
        for rank, (path, _) in enumerate(ranked, 1):
            inverse_rank[path] += 1 / (5 + rank)
    distractors = sorted(inverse_rank.keys() - set(targets), key=lambda path: (-inverse_rank[path], path))
    return [*targets, *distractors[:width - len(targets)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "device": "cpu", "metrics": {}, "role_contrast_audit": {}}

    def publish(phase):
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying the role reversal corpora and the pinned catalog")
    root = TASK / "datasets"
    golden = root / "checkdata/goldensynthetic"
    training = corpus(spec["training_roles"], root / "syntheticdata")
    development = corpus(spec["development_roles"], golden)
    held = development + list(registered_native_annotations(TASK))
    for path in sorted(golden.glob("*.jsonl")):
        if path.stem != spec["development_roles"]["id"] and "replay" not in path.stem:
            held.extend(read_jsonl(path))
    for path in sorted((root / "checkdata/golden").glob("*.jsonl")):
        held.extend(read_jsonl(path))
    blocked_groups = {key for row in held for key in row_keys(row)}
    blocked_families = {family for row in held for family in referenced_families(row)}
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed catalog search changed")
    package = "role_contrast_audit_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, method="lexical-v2")
    classifier.warm()
    search_type = import_module(f"{package}.machine_function_search").MachineFunctionSearch
    search = search_type(classifier.catalog, classifier.search)
    width = classifier.config["hybrid_limit"]
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, rows in (("training", training), ("development", development)):
            chosen = []
            counts, locales, branches, formats = Counter(), Counter(), Counter(), Counter()
            result["role_contrast_audit"][name] = {"counts": counts, "locales": locales,
                                                   "branches": branches, "formats": formats}
            for left, right, families in paired_roles(rows):
                counts["source_groups"] += 1
                if name == "training" and (blocked_families & families
                        or any(blocked_groups.intersection(row_keys(row)) for row in (left, right))):
                    counts["excluded_eval_overlap"] += 1
                else:
                    chosen.append((left, right, families))
            flat = [row for pair in chosen for row in pair[:2]]
            if name == "training":
                validate_split_groups({"training": flat, "evaluation": held}, row_keys)
            with TemporaryDirectory(dir=folder) as temporary:
                products = supplier_products(flat, Path(temporary), parse)
            for left, right, families in chosen:
                if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall:
                    complete = False
                    break
                targets = left["expected"], right["expected"]
                if any(path.count("/") != 3 or path not in classifier.catalog.nodes for path in targets):
                    raise ValueError("A role target is outside the official catalog")
                left_product, right_product = products[left["id"]], products[right["id"]]
                first = search.retrieve_product(left_product, 24)
                second = search.retrieve_product(right_product, 24)
                shortlist = common_options(first, second, targets, width)
                standard = (search.retrieve_product(left_product, width), search.retrieve_product(right_product, width))
                for limit, rankings in ((width, standard), (24, (first, second))):
                    lists = [{path for path, _ in ranked} for ranked in rankings]
                    counts[f"both_own_at_{limit}"] += all(target in options for target, options in zip(targets, lists, strict=True))
                    counts[f"both_conflicting_at_{limit}"] += all(set(targets) <= options for options in lists)
                counts["full_common_options"] += len(shortlist) == width
                counts["audited"] += 1
                locales[left["language"]] += 1
                branches[left["expected"].split("/", 1)[0]] += 1
                formats["/".join(sorted({left["format"], right["format"]}))] += 1
                output.write(json.dumps({"split": name, "group": left["group"], "families": sorted(families),
                                         "ids": [left["id"], right["id"]], "targets": targets,
                                         "common_options": shortlist, "language": left["language"]}) + "\n")
            output.flush()
            publish(f"Audited {counts['audited']} independent {name} role-reversal groups")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved the disjoint evidence-role contrast audit")


if __name__ == "__main__":
    main()
