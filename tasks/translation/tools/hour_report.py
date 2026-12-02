"""Record the second Teacher session without replacing earlier evaluations."""

import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import tempfile

from framework.methodology.state import ROOT, prepare, read_json, write_json
from framework.reporting.html import bullets, render, table

TASK = ROOT / "tasks/translation"
ID = "teacher-translation-1h-20261202"
ASSETS = TASK / "assets/sessions" / ID
DASHBOARD = TASK / "deliverables/CurrentState"
DEVELOPMENT = ("markers", "terminology", "copy-prompt", "pivot", "fidelity", "catalog")
STAGES = (*DEVELOPMENT, "confirmation", "source", "context", "glossary", "long", "catalog-confirm")


def headings(records):
    for stage, receipt in records.items():
        for arm, result in receipt["results"].items():
            count = result["placeholder_cases"]
            yield (stage, arm, result["count"], f"{result['mean_character_similarity']:.3f}",
                   result["exact"], result["critical_failures"],
                   f"{result['placeholder_exact']}/{count}" if count else "—", result["empty_outputs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("started_at", type=datetime.fromisoformat)
    parser.add_argument("candidate", choices=("terminology", "fidelity", "expanded"))
    parser.add_argument("prompt", choices=("plain", "copy"))
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    records = {stage: read_json(ASSETS / f"{stage}.json") for stage in STAGES
               if stage != "catalog-confirm" or (ASSETS / f"{stage}.json").exists()}
    finished = datetime.now(timezone.utc)
    elapsed = (finished - args.started_at).total_seconds()
    prep = prepare(TASK)
    record = {
        "id": ID, "status": "completed", "started_at": args.started_at.isoformat(),
        "finished_at": finished.isoformat(), "experimental_budget_seconds": 3600,
        "wall_seconds": round(elapsed), "compute_seconds": round(sum(row["seconds"] for row in records.values()), 2),
        "task_version": prep["state"]["task_version"], "framework_version": prep["state"]["framework_version"],
        "changed_inputs": prep["changes"]["inputs"], "source_alignment": {"prefix_mib": 128, "nl-fr": 4623, "en-fr": 66},
        "selection": {"general_adapter": args.candidate, "general_prompt": args.prompt,
                      "placeholder_challenger": {"adapter": "terminology", "prompt": "copy"}},
        "teacher_manual_review": (TASK / "experiments/evaluations/teacher-translation-1h-manual.json"
                                   ).relative_to(ROOT).as_posix(),
        "stages": records, "review": args.review.resolve().relative_to(ROOT).as_posix(),
    }
    evaluation = TASK / "experiments/evaluations" / f"{ID}.json"
    manual = read_json(ROOT / record["teacher_manual_review"])
    manual_rows = [
        ("Frozen synthetic subset", name, len(ids), len(manual["cases"]))
        for name, ids in manual["meaning_adequate"].items()
    ] + [
        ("Original supplier passages", name, len(ids), manual["original_source_panel"]["requests"])
        for name, ids in manual["original_source_panel"]["meaning_adequate"].items()
    ]
    write_json(evaluation, record)
    columns = ("Stage", "Arm", "Requests", "Similarity", "Exact matches", "Critical failures",
               "Placeholder preservation", "Empty outputs")
    frozen_stages = ("confirmation", "source", "catalog-confirm")
    frozen = table(columns, list(headings({k: records[k] for k in frozen_stages if k in records})))
    confirmation = records["confirmation"]["results"]
    directions = table(("Direction", "Arm", "Requests", "Character similarity", "Critical failures"),
                       [(direction, arm, result["count"], f"{result['mean_character_similarity']:.3f}",
                         result["critical_failures"])
                        for direction in confirmation["expanded"]["directions"]
                        for arm, values in confirmation.items()
                        for result in [values["directions"][direction]]])
    fit = table(("Arm", "Updates", "Groups", "Exposures", "Run seconds", "Peak CUDA GiB"),
                [(key, row["training"]["updates"], row["training"]["groups"],
                  row["training"]["exposures"], f"{row['seconds']:.1f}", f"{row['peak_gpu_bytes']/1024**3:.2f}")
                 for key, row in records.items() if row["training"]])
    render(DASHBOARD / f"{ID}.html", "Translation Teacher session",
           f"RTX 5090. The general experimental reference uses {args.candidate} with the {args.prompt} prompt.", [

               ("Frozen results", frozen), ("Frozen synthetic results by direction", directions),
               ("Teacher review of meaning", table(("Panel", "Arm", "Adequate", "Reviewed"), manual_rows)),

               ("Development experiments", table(columns, list(headings({k: records[k] for k in DEVELOPMENT})))),
               ("Context disambiguation", table(("Arm", "Accepted terms", "Requests", "Both meanings correct", "Pairs"),
                 [(arm, r["accepted"], r["requests"], r["both_senses_correct"], r["disjoint_pairs"])
                  for arm, r in records["context"]["results"].items()])),
               ("Preferred terms", table(("Arm", "Preferred term used", "Requests", "Character similarity"),
                 [(arm, r["preferred_term_used"], r["count"], f"{r['mean_character_similarity']:.3f}")
                  for arm, r in records["glossary"]["results"].items()])),
               ("Longer text and formatting", table(("Arm", "Layout preserved", "Requests", "Character similarity"),
                 [(arm, r["layout_preserved"], r["count"], f"{r['mean_character_similarity']:.3f}")
                  for arm, r in records["long"]["results"].items()])),
               ("CUDA training", fit),
               ("Teacher review", "<pre style='white-space:pre-wrap'>" + escape(args.review.read_text()) + "</pre>"),
           ])
    render(DASHBOARD / "index.html", "Context-aware translation", "Task version 0.1.0. Experimental checkpoints.", [
        ("Latest session", f'<a href="{ID}.html">CUDA Teacher session</a>'),
        ("Frozen results", frozen),
        ("Previous session", '<a href="teacher-translation-30m-20261202.html">Initial CUDA Teacher session</a>'),
        ("Limitations", bullets(["Short frozen panels. Supplier passages have Teacher-authored references.",
                                 "No stable release has been published."])),
    ])
    state = prep["state"]
    rel = evaluation.relative_to(ROOT).as_posix()
    state["sessions"] = [row for row in state["sessions"] if row["id"] != ID]
    state["sessions"].append({"id": ID, "status": "completed", "record": rel})
    state["experiments"] = [row for row in state["experiments"] if row["receipt"] != rel]
    state["experiments"].extend({"stage": stage, "receipt": rel} for stage in records)
    state["evaluations"] = [path for path in state["evaluations"] if path != rel] + [rel]
    state["checkpoints"] = [row for row in state["checkpoints"] if f"/{ID}/" not in row["checkpoint"]]
    state["checkpoints"].extend(row["training"] for row in records.values() if row["training"])
    state["placeholder_experimental_candidate"] = {
        "checkpoint": records["terminology"]["training"]["checkpoint"], "prompt": "copy", "evaluation": rel,
    }
    if args.candidate != "expanded":
        state["best_experimental_checkpoint"] = records[args.candidate]["training"]["checkpoint"]
    state["best_experimental_prompt"] = args.prompt
    state["datasets"]["hour_curriculum"] = "translation-hour-20261202-v1"
    state["next_steps"] = [
        "Collect independently reviewed parallel technical texts and native German supplier passages.",
        "Check meaning, domain terms and condition preservation on a larger real panel.",
        "Add protected evaluation for longer technical text and formatting preservation.",
    ]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = prep[key]
    # The raw inventory includes a legacy filename that is represented by a surrogate.
    with tempfile.NamedTemporaryFile(dir=TASK, prefix=".TASK_STATE.", delete=False) as output:
        stage = Path(output.name)
        try:
            output.write((json.dumps(state, ensure_ascii=True, indent=2) + "\n").encode("ascii"))
            output.flush()
            stage.replace(TASK / "TASK_STATE.json")
        finally:
            stage.unlink(missing_ok=True)
    index = read_json(ROOT / "PROJECT_INDEX.json")
    index["tasks"]["translation"].update(status="experimental", latest_session=ID)
    write_json(ROOT / "PROJECT_INDEX.json", index)


if __name__ == "__main__":
    main()
