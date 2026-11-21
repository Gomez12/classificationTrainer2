"""Measure the existing classifier after disabling a witnessed direct route."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from title_trial import predicted, quality


ROUTES = {"direct_title": "direct_title", "direct_structured_cutting_tool": "structured_cutting_tool"}


class DisabledResolver:
    def choose(self, product):
        return None


def select_routes(spec, session, bundle_checksum):
    control = spec["route_trace"]
    source = next(row for row in session["rounds"] if row["round"] == control["round"])
    if (source["status"] != "measured" or not source.get("teacher_review")
            or source["standalone_bundle"]["manifest_sha256"] != bundle_checksum
            or source["diagnostics"]["sha256"] != control["sha256"]):
        raise ValueError("Expected reviewed routes from the unchanged classifier")
    path = (ROOT / source["diagnostics"]["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != control["sha256"]:
        raise ValueError("The recorded route trace differs from its fingerprint")
    source_config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{control['round']:02}.json")
    if any(source_config[key] != spec[key] for key in ("panels", "sample_seed", "models", "catalog_version")):
        raise ValueError("The fallback scope differs from the traced inference scope")
    selected = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["route"] in ROUTES:
                selected[row["suite"]][row["id"]] = row
    if sum(map(len, selected.values())) != control["selected_cases"]:
        raise ValueError("Some previously traced direct routes are missing")
    return selected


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
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "panels": {}}
    outcomes = defaultdict(lambda: defaultdict(list))

    def publish(phase):
        current.update(phase=phase, updated_at=now(), panel_scores={
            name: {method: quality(rows) for method, rows in arms.items()} for name, arms in outcomes.items()},
            peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Verifying the reviewed direct cases and pinned LFM3 package")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The standalone classifier differs from the reviewed route trace")
    selected = select_routes(spec, session, checksum)
    package = "route_fallback_runtime"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    current.update(device=engine.model.device, standalone_bundle={"release_id": manifest["release_id"],
                   "path": bundle.relative_to(ROOT).as_posix(), "manifest_sha256": checksum})

    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, references in selected.items():
            panel = spec["panels"][name]
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            row_by_id = {row["id"]: row for row in rows}
            descriptor = current["panels"][name] = {"target": len(references), "paired": 0, "label": panel["label"],
                "evidence_kind": "native provisional" if "native_review" in panel else "Golden Synthetic development"}
            for locator, reference in references.items():
                if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall:
                    complete = False
                    break
                label = row_by_id[locator]
                expected = label["expected"]
                product = products[locator]
                if expected != reference["expected"] or label.get("validation_status") != reference["validation_status"]:
                    raise ValueError("The expected label changed after the route trace")
                original, original_info = engine.classify(product)
                anchor = reference["route"].removeprefix("direct_")
                if (not original_info.get(f"{anchor}_anchor") or original_info["model_seconds"] is not None
                        or predicted(original) != (reference["recorded_status"], reference["recorded_prediction"])):
                    raise ValueError("The same direct decision must be reproduced before testing fallback")
                attr = ROUTES[reference["route"]]
                resolver = getattr(engine, attr)
                try:
                    setattr(engine, attr, DisabledResolver())
                    challenger, challenger_info = engine.classify(product)
                finally:
                    setattr(engine, attr, resolver)
                for method, result, info in (("reference", original, original_info), ("challenger", challenger, challenger_info)):
                    status, leaf = predicted(result)
                    if leaf and (leaf not in engine.catalog.nodes or leaf not in info["candidates"]):
                        raise ValueError("The fallback returned an invalid catalog leaf")
                    if label.get("validation_status") != "unresolved":
                        outcomes[name][method].append((expected, leaf == expected, status, leaf, info["candidates"]))
                    output.write(json.dumps({"suite": name, "id": locator, "group": label["group"], "method": method,
                        "route_removed": reference["route"], "expected": expected, "prediction": leaf, "status": status,
                        "candidates": info["candidates"], "model_seconds": info["model_seconds"], "margin": info["margin"],
                        "validation_status": label.get("validation_status")}, ensure_ascii=False) + "\n")
                descriptor["paired"] += 1
            output.flush()
            publish(f"Measured direct-route fallback for {name}")
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved fallback decisions for all witnessed direct-title and cutting-tool cases")


if __name__ == "__main__":
    main()
