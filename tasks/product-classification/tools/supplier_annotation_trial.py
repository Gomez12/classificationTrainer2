"""Measure the provenance and reliability of supplier category annotations."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from defusedxml.ElementTree import iterparse

from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from native_review import read_native_review


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def group_annotations(member, available):
    """Yield group intervals and explicit EZ-base leaf identifiers."""
    stack = []
    count = number = 0
    group = None
    with member.open("rb") as stream:
        for event, node in iterparse(stream, events=("start", "end"), forbid_dtd=True, forbid_external=True):
            name = tag(node)
            if event == "start":
                stack.append(node)
                depth = len(stack)
                if depth > 96:
                    raise ValueError("Supplier XML exceeds the supported nesting depth")
                if depth == 3 and name == "ArticleGroup" and tag(stack[1]) == "ArticleGroups":
                    number += 1
                    if not available():
                        break
                    group = (node.get("id") or f"group:{number}", count + 1, set())
                continue
            if group is not None:
                depth = len(stack)
                if depth == 5 and name == "Article" and tag(stack[-2]) == "Articles":
                    count += 1
                if depth == 5 and name == "Classification" and tag(stack[-2]) == "Classifications":
                    group[2].add(node.get("id") or "")
                if depth == 3 and name == "ArticleGroup":
                    raw_group, first, labels = group
                    yield sha256(raw_group.encode()).hexdigest(), first, count, labels
                    group = None
            stack.pop()
            if stack:
                stack[-1].remove(node)
            node.clear()


def review_status(row, group_path):
    expected = row["expected"]
    if not group_path or not expected:
        return {
            "outcome": ("without_annotation" if not group_path else "annotation_on_unsupported_case"),
            "shared_levels": 0,
        }
    levels = 0
    for actual, known in zip(group_path.split("/"), expected.split("/"), strict=True):
        if actual != known:
            break
        levels += 1
    return {"outcome": "exact" if group_path == expected else "different", "shared_levels": levels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"])
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "supplier_annotations": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 18 and datetime.now(timezone.utc) < wall - timedelta(seconds=18)

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss, device="cpu")
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Validating the pinned supplier archive and the annotated catalog", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    file_reader = reader(bundle, "supplier_annotation_runtime")
    archives = import_module("supplier_annotation_runtime.supplier_archive")
    index = import_module("supplier_annotation_runtime.catalog").Catalog(bundle / manifest["catalog"]["path"])
    lookup = defaultdict(set)
    for leaf in index.leaves:
        lookup[leaf.rsplit("/", 1)[1]].add(leaf)
    paths = {identifier: leaves.pop() for identifier, leaves in lookup.items() if len(leaves) == 1}
    measured = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for descriptor in spec["sources"]:
            source = descriptor["source"]
            if Path(source).name != source:
                raise ValueError("Invalid supplier path")
            path = TASK / "input/DirtyInputData" / source
            if digest(path) != receipt["input_fingerprints"]["DirtyInputData/" + source]:
                raise ValueError("Supplier file differs from the prepared session input")
            refs = {}
            for native in descriptor.get("reviews", ()):
                review, _, _ = read_native_review(TASK, native, index, manifest["catalog"]["sha256"], file_reader)
                if review["source_name"] != source:
                    raise ValueError("Native review belongs to a different supplier source")
                for locator, row in review["records"].items():
                    position = int(locator.removeprefix("article:"))
                    if position in refs:
                        raise ValueError("Reviewed source locators must be disjoint")
                    refs[position] = (locator, row, review["id"])
            positions = sorted(refs)
            counts = Counter()
            matches = Counter()
            branches = Counter()
            summary = {"source": source, "counts": counts, "review_matches": matches,
                       "annotated_branches": branches, "references": len(refs), "hash_matches": 0}
            result["supplier_annotations"][source] = summary
            with archives.webshop_member(path) as archive:
                if archive is None:
                    raise ValueError("Expected a safe WebshopXML ZIP input")
                member, language = archive
                summary["language"] = language
                for group, first, end, labels in group_annotations(member, available):
                    counts["groups"] += 1
                    counts["articles"] = end
                    options = {paths[label] for label in labels if label in paths}
                    if not labels:
                        key = "no_annotation"
                    elif not options:
                        key = "unmapped"
                    elif len(options) > 1:
                        key = "multiple_or_unknown"
                    else:
                        leaf_candidate = next(iter(options))
                        foreign = labels - set(leaf_candidate.split("/"))
                        key = "leaf_with_other_ids" if foreign else "one_valid_leaf"
                    counts[f"{key}_groups"] += 1
                    counts[f"{key}_articles"] += end - first + 1
                    leaf = next(iter(options)) if key in {"one_valid_leaf", "leaf_with_other_ids"} else None
                    if leaf:
                        branches[leaf.split("/", 1)[0]] += 1
                    for position in positions[bisect_left(positions, first):bisect_left(positions, end + 1)]:
                        locator, row, review_id = refs[position]
                        if row["group_sha256"] != group:
                            raise ValueError("Supplier annotation group differs from the frozen product reference")
                        summary["hash_matches"] += 1
                        details = review_status(row, leaf)
                        matches[f"{row['validation_status']}/{details['outcome']}"] += 1
                        summary.setdefault("by_review", {}).setdefault(review_id, Counter())[
                            f"{row['validation_status']}/{details['outcome']}"
                        ] += 1
                        output.write(json.dumps({"source": source, "review": review_id, "id": locator, "group_sha256": group,
                                                  "expected": row["expected"], "supplier_annotation": leaf,
                                                  "annotation_kind": key, "label_status": row["validation_status"],
                                                  **details}) + "\n")
                    if counts["groups"] % 1000 == 0:
                        publish(f"Reviewing supplier category annotations · {source} · {counts['groups']:,} groups")
            output.flush()
            expected = receipt["source_profile"][source]
            summary["complete"] = (counts["groups"], counts["articles"]) == (expected["groups"], expected["articles"])
            if not summary["complete"]:
                measured = False
                break
            if summary["hash_matches"] != len(refs):
                raise ValueError("A completed audit missed a frozen reference product")
    result.update(status="measured" if measured else "partial", finished_at=now())
    publish("Saved supplier annotation provenance and comparison counts", True)


if __name__ == "__main__":
    main()
