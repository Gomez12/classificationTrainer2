"""Publish the first Teacher session receipts and its static dashboard."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

from framework.methodology.state import ROOT, prepare, read_json, write_json
from framework.reporting.html import bullets, render, table

TASK = ROOT / "tasks/translation"
SESSION_ID = "teacher-translation-30m-20261202"
SESSION = TASK / "assets/sessions" / SESSION_ID
EVALUATIONS = TASK / "experiments/evaluations"
DASHBOARD = TASK / "deliverables/CurrentState"
DEVELOPMENT = ("baseline", "adaptation", "expanded", "catalog", "contrast")
STAGES = (*DEVELOPMENT, "confirmation", "context", "context-transfer", "translation-transfer")


def score_rows(panel, metrics):
    for name, result in metrics.items():
        yield (panel, name, result["count"], result["exact"],
               f"{result['mean_character_similarity']:.3f}", result["critical_failures"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("adaptation", "expanded", "catalog", "contrast"))
    parser.add_argument("started_at", type=datetime.fromisoformat)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    finished = datetime.now(timezone.utc)
    elapsed = round((finished - args.started_at).total_seconds())
    profile = read_json(SESSION / "profile.json")
    prep = prepare(TASK)
    receipts = {stage: read_json(SESSION / f"{stage}.json") for stage in STAGES}
    report = {
        "id": SESSION_ID, "started_at": args.started_at.isoformat(), "finished_at": finished.isoformat(),
        "wall_seconds": elapsed, "authorized_experiment_seconds": 1800,
        "source_profile": {"files": len(profile), "sampled": sum(bool(r.get("sample")) for r in profile),
                           "bytes": sum(r["bytes"] for r in profile), "formats": Counter(r["format"] for r in profile),
                           "verified_catalog_languages": ["nl", "fr", "en"],
                           "reviewed_catalog_groups": 25, "aligned_catalog_candidates": 1826,
                           "aligned_parent_groups": 617},
        "selection": args.candidate, "stable_release": None, "stages": receipts,
        "compute_seconds": round(sum(receipt["seconds"] for receipt in receipts.values()), 1),
        "review": args.review.relative_to(ROOT).as_posix(),
    }
    record_path = EVALUATIONS / f"{SESSION_ID}.json"
    write_json(record_path, report)

    dev = [row for stage in DEVELOPMENT for row in score_rows("Development", receipts[stage]["results"])]
    confirmation = receipts["confirmation"]
    confirmed_arm = next(arm for arm in confirmation["results"] if arm != "baseline")
    frozen = [row for panel, metrics in confirmation["panels"].items() for row in score_rows(panel, metrics)]
    frozen.extend(score_rows("Fresh translation transfer", receipts["translation-transfer"]["results"]))
    contexts = {stage: receipts[stage]["results"] for stage in ("context", "context-transfer")}
    checkpoint_rows = [
        (stage, receipt["training"]["updates"], receipt["training"].get("groups", 14),
         receipt["training"]["exposures"], f"{receipt['seconds']:.1f}", f"{receipt['peak_gpu_bytes'] / 1024**3:.2f}")
        for stage, receipt in receipts.items() if receipt.get("training")
    ]
    sections = [
        ("Development and frozen evaluation", table(
            ("Panel", "Arm", "Requests", "Exact", "Character similarity", "Critical token failures"), dev + frozen)),
        ("Frozen results by direction", table(
            ("Panel", "Direction", "Baseline similarity", f"{confirmed_arm} similarity", "Requests"),
            [(panel, direction, f"{score['mean_character_similarity']:.3f}",
              f"{metrics[confirmed_arm]['directions'][direction]['mean_character_similarity']:.3f}", score["count"])
             for panel, metrics in confirmation["panels"].items()
             for direction, score in metrics["baseline"]["directions"].items()])),
        ("Context disambiguation", table(
            ("Panel", "Arm", "Accepted terms", "Requests", "Both senses correct", "Scorable sense pairs"),
            [(stage, name, counts["accepted"], counts["requests"],
              counts["both_senses_correct"], counts["disjoint_pairs"])
             for stage, results in contexts.items() for name, counts in results.items()])),
        ("Trainable checkpoints", table(
            ("Arm", "Updates", "Groups", "Exposures", "Run seconds", "Peak CUDA GiB"), checkpoint_rows)),
        ("Scope and limitations", bullets([
            f"Sampled {len(profile)} local files.",
            "Training consumed translations of passages and labels. The source profilers were Teacher-side tools.",
            "Development and confirmation use different groups. All twelve translation directions are represented.",
            "Confirmation data are synthetic. Character similarity is a diagnostic proxy.",
            "The initial local model-load attempt failed due to a module name collision and succeeded after renaming.",
            "The selected adapter is experimental. No stable release was published.",
        ])),
        ("Teacher review", "<pre style='white-space:pre-wrap'>" + escape(args.review.read_text()) + "</pre>"),
    ]
    render(DASHBOARD / f"{SESSION_ID}.html", "Context-aware translation Teacher session",
           f"LFM3-1.7B on RTX 5090. Selected adapter: {args.candidate}.", sections)
    render(DASHBOARD / "index.html", "Context-aware translation",
           "Task version 0.1.0. Initial model and curriculum evaluation.", [
               ("Latest session", f'<p><a href="{SESSION_ID}.html">{SESSION_ID}</a></p>'),
               ("Frozen confirmation", sections[0][1]),
               ("Context disambiguation", sections[2][1]),
               ("State", bullets(["Latest adapter is experimental.", "Next focus: technical terminology and ambiguity."])),
           ])

    state_path = TASK / "TASK_STATE.json"
    state = prep["state"]
    rel = record_path.relative_to(ROOT).as_posix()
    state["experiments"] = [{"stage": stage, "receipt": rel} for stage in STAGES]
    state["datasets"] = {"synthetic": "technical-20261202-v1",
                         "golden_synthetic": "technical-20261202-v1"}
    state["checkpoints"] = [receipt["training"] for receipt in receipts.values() if receipt.get("training")]
    state["evaluations"] = [rel]
    state["best_experimental_checkpoint"] = receipts[args.candidate]["training"]["checkpoint"]
    state["sessions"] = [{"id": SESSION_ID, "status": "completed", "record": rel}]
    state["unfinished_work"] = ["Evaluate longer real passages with independently reviewed references.",
                               "Build the production inference interface after model validation."]
    state["next_steps"] = ["Expand aligned training texts and German source coverage.",
                           "Evaluate explicit placeholder preservation on fresh passages.",
                           "Improve contextual terminology and validate on fresh groups."]
    state["known_problems"] = ["Current model makes terminology errors in held-out translation.",
                               "Synthetic evaluation cannot measure performance on real supplier passages."]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = prep[key]
    # A supplier filename contains a byte that cannot be decoded as UTF-8.
    state_path.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n", encoding="ascii")
    index = read_json(ROOT / "PROJECT_INDEX.json")
    index["tasks"]["translation"].update(status="experimental", latest_session=SESSION_ID)
    write_json(ROOT / "PROJECT_INDEX.json", index)


if __name__ == "__main__":
    main()
