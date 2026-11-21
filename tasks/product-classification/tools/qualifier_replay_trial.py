"""Replay exact published outcomes with article qualifier conflict checks."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from article_material_guard import ArticleMaterialGuard
from breadth_trial import load_panel
from catalog_qualifier_guard import CatalogQualifierGuard
from certified_hardware import CertifiedHardware
from compatibility_only_review import CompatibilityOnlyReview
from declared_interface_guard import DeclaredInterfaceGuard
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from title_trial import quality


def paired_source(spec, source, runs, folder, checksum, catalog_digest):
    number = source["round"]
    arm = source["arm"]
    measured = runs[number]
    measured_bundle = measured.get("challenger_bundle") if arm == "challenger" else None
    measured_bundle = measured_bundle or measured["standalone_bundle"]
    if arm not in {"reference", "challenger"} or measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("Replay requires a fully reviewed source run")
    config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{number:02}.json")
    original = folder / f"diagnostics-{number:02}.jsonl"
    if (digest(original) != source["diagnostics_sha256"]
            or measured["diagnostics"]["sha256"] != source["diagnostics_sha256"]
            or measured_bundle["manifest_sha256"] != checksum
            or config["catalog_version"] != spec["catalog_version"]):
        raise ValueError("Replay trace, package or catalog reference changed")
    selected = {name: {} for name in source["panels"]}
    for row in read_jsonl(original):
        if row["method"] == arm and row["suite"] in selected:
            panel = selected[row["suite"]]
            if row["id"] in panel or row.get("recorded_reference"):
                raise ValueError("Replay expected unique fresh source decisions")
            panel[row["id"]] = row
    for name, by_id in selected.items():
        panel = config["panels"][name]
        if len(by_id) != panel["count"] or not by_id:
            raise ValueError("The source outcome panel was not fully measured")
        if native := panel.get("native_review"):
            existing = read_json(TASK / "experiments/candidates/native" / identifier(native["file"]))
            if existing["catalog_sha256"] != catalog_digest:
                raise ValueError("Native Teacher reference uses another catalog")
        elif panel.get("split") != "Golden Synthetic development":
            raise ValueError("Only development examples are eligible for this replay")
        yield name, panel, config["sample_seed"], by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=12)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "device": "cpu", "started_at": now(), "metrics": {}, "panels": {},
               "qualifier_audit": {}, "panel_scores": {}}

    def publish(phase):
        memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        current.update(phase=phase, updated_at=now(), peak_process_rss_bytes=memory)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Verifying the catalog and archived standalone classifications")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The expected standalone bundle changed")
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "manifest_sha256": checksum,
                                    "path": bundle.relative_to(ROOT).as_posix()}
    catalog_digest = manifest["catalog"]["sha256"]
    parse = reader(bundle, "qualifier_replay_runtime")
    engine = import_module("qualifier_replay_runtime.classifier").Classifier(bundle, method="lexical-v2")
    policy = spec.get("replay_policy", "qualifiers")
    if policy not in {"qualifiers", "article_material", "article_interface", "certification", "compatibility_only"}:
        raise ValueError("Unknown catalog replay policy")
    certification = policy == "certification"
    compatibility = policy == "compatibility_only"
    guards = {"qualifiers": CatalogQualifierGuard, "article_material": ArticleMaterialGuard,
              "article_interface": DeclaredInterfaceGuard,
              "certification": CertifiedHardware,
              "compatibility_only": CompatibilityOnlyReview}
    guard = guards[policy](engine.catalog)
    alternate = "unique_catalog_path" if certification else "compatible_sibling"
    arms = ("reference", "challenger") if compatibility else ("reference", "challenger", alternate)
    current["replay_policy"] = policy
    runs = {run["round"]: run for run in progress["rounds"]}
    complete = True
    seen = set()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for source in spec["qualifier_sources"]:
            for name, panel, seed, previous in paired_source(spec, source, runs, folder, checksum, catalog_digest):
                if name in current["panels"]:
                    raise ValueError("Each panel must appear exactly once")
                rows, products = load_panel(panel, seed, parse, engine, manifest, folder)
                if set(previous) != {row["id"] for row in rows}:
                    raise ValueError("The current parser reconstructed a different set of products")
                cases = {"target": len(rows), "paired": 0, "label": panel["label"],
                         "evidence_kind": "native provisional" if panel.get("native_review") else "Golden Synthetic development",
                         "groups": len({row["group"] for row in rows}),
                         "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                         "branches": len({row["expected"].split("/", 1)[0] for row in rows if row["expected"]}),
                         "unresolved": sum(row.get("validation_status") == "unresolved" for row in rows)}
                current["panels"][name] = cases
                audit = Counter()
                outcomes = {arm: [] for arm in arms}
                for row in rows:
                    if monotonic() >= args.deadline - 12 or datetime.now(timezone.utc) >= deadline:
                        complete = False
                        break
                    verified = previous[row["id"]]
                    product = products[row["id"]]
                    identity = product.source, product.location
                    if (identity in seen or row["expected"] != verified["expected"] or row["group"] != verified["group"]
                            or row.get("validation_status") != verified["validation_status"]
                            or product.language != verified["evaluated_input_language"]):
                        raise ValueError("A duplicate or changed normalized source outcome was detected")
                    seen.add(identity)
                    issued = verified["prediction"]
                    candidates = verified["candidates"]
                    proposed = None
                    review_reason = None
                    if certification:
                        if verified["status"] == "needs_review" and len(candidates) >= 2:
                            proposed = guard.choose(product)
                        explicit, conflicts, sibling = {}, {}, None
                        audit["certified_paths"] += proposed is not None
                        audit["certified_paths_already_offered"] += bool(proposed and proposed in candidates)
                    elif compatibility:
                        explicit, conflicts, sibling = {}, {}, None
                        review_reason = guard.choose(product)
                        audit["compatibility_only"] += review_reason is not None
                        audit["withheld_existing_issue"] += bool(review_reason and issued)
                    else:
                        explicit, conflicts, sibling = guard.compare(product.evidence, issued, candidates)
                    if ((sibling and (sibling not in candidates or sibling not in engine.catalog.leaves))
                            or (proposed and proposed not in engine.catalog.leaves)):
                        raise ValueError("The proposed correction would introduce an invalid option")
                    audit["declared_articles"] += bool(explicit)
                    audit["declared_issues"] += bool(explicit and issued)
                    audit["conflicts"] += bool(conflicts)
                    audit["supported_sibling"] += sibling is not None
                    audit.update(f"conflict_{key}" for key in conflicts)
                    for arm in arms:
                        leaf, status = issued, verified["status"]
                        if proposed and (arm == alternate or (arm == "challenger" and proposed in candidates)):
                            leaf, status = proposed, "classified"
                        elif conflicts and arm != "reference":
                            leaf = sibling if arm == alternate else None
                            status = "classified" if leaf else "needs_review"
                        elif compatibility and arm == "challenger" and review_reason and status == "classified":
                            leaf, status = None, "needs_review"
                        if row.get("validation_status") != "unresolved":
                            outcomes[arm].append((row["expected"], leaf == row["expected"], status, leaf, candidates))
                    output.write(json.dumps({"suite": name, "id": row["id"], "group": row["group"],
                                             "expected": row["expected"], "issued": issued, "status": verified["status"],
                                             "validation_status": verified["validation_status"], "explicit": explicit,
                                             "conflicts": conflicts, "compatible_sibling": sibling,
                                             **({"review_reason": review_reason} if compatibility else {}),
                                             "certified_path": proposed, "candidates": candidates}) + "\n")
                    cases["paired"] += 1
                current["panel_scores"][name] = {arm: quality(values) for arm, values in outcomes.items()}
                current["qualifier_audit"][name] = audit
                output.flush()
                publish(f"Replayed catalog {policy} · {name} {cases['paired']}/{cases['target']}")
                if not complete:
                    break
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish(f"Saved matched catalog {policy} measurements")


if __name__ == "__main__":
    main()
