"""Persist the half-hour session and its measured results after the window ends."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from framework.methodology.state import ROOT, prepare, read_json, write_json
from framework.reporting.html import render, table

TASK = ROOT / "tasks/translation"
IDENTIFIER = "teacher-translation-full30-20261202"
SESSION = TASK / "assets/sessions" / IDENTIFIER
DASHBOARD = TASK / "deliverables/CurrentState"


def write_state(path, value):
    # One supplier filename contains a legacy byte. Escape it in the persistent inventory.
    with NamedTemporaryFile(dir=path.parent, prefix=".TASK_STATE.", delete=False) as stream:
        stage = Path(stream.name)
        try:
            stream.write((json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode("ascii"))
            stream.flush()
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    window = read_json(SESSION / "window.json")
    start = datetime.fromisoformat(window["start"])
    end = datetime.fromisoformat(window["end"])
    now = datetime.now(timezone.utc)
    if now < end or (end - start).total_seconds() != 1800:
        raise ValueError("The full 30-minute window has not elapsed")
    stages = {}
    for name in ("decode", "adapt", "prompts", "brief", "cycle", "contrast", "confirm", "regression",
                 "context", "context-transfer", "context-cue", "abbreviation", "templates"):
        path = SESSION / f"{name}.json"
        if path.is_file():
            stages[name] = read_json(path)
    if not {"decode", "adapt", "brief", "confirm"} <= stages.keys():
        raise ValueError("Missing required session measurements")
    decision = read_json(SESSION / "decision.json")
    manual_path = TASK / "experiments/evaluations/teacher-translation-full30-manual.json"
    manual = read_json(manual_path)
    record = {
        "id": IDENTIFIER, "window": window, "recorded_at": now.isoformat(), "elapsed_seconds": 1800,
        "stages": stages, "decision": decision,
        "cuda_seconds": round(sum(stage["seconds"] for stage in stages.values()), 2),
        "manual_review": manual_path.relative_to(ROOT).as_posix(),
        "teacher_review": args.review.resolve().relative_to(ROOT).as_posix(),
        "input_fingerprints": read_json(SESSION / "inputs-frozen.json"),
    }
    output = TASK / "experiments/evaluations" / f"{IDENTIFIER}.json"
    write_json(output, record)
    directions = stages["confirm"]["results"]
    scores = [
        (name, arm, stats["count"], f'{stats["mean_character_similarity"]:.3f}', stats["critical_failures"])
        for name, stage in stages.items() for arm, stats in stage["results"].items() if "count" in stats
    ]
    meaning = [(arm, len(items), manual["requests"]) for arm, items in manual["meaning_adequate"].items()]
    by_direction = [
        (arm, direction, row["count"], f'{row["mean_character_similarity"]:.3f}', row["critical_failures"])
        for arm, values in directions.items() for direction, row in values["directions"].items() if row["count"]
    ]
    frozen = table(("Original-text arm", "Meaning adequate", "Reviewed requests"), meaning)
    context = table(("Panel", "Arm", "Accepted terms", "Requests", "Both senses", "Scorable pairs"),
                    [(panel, arm, row["accepted"], row["requests"], row["both_senses_correct"], row["disjoint_pairs"])
                     for panel in ("context", "context-transfer", "context-cue")
                     for arm, row in stages.get(panel, {}).get("results", {}).items()])
    original_short = manual["abbreviated_originals"]
    abbreviations = table(("Arm", "Meaning adequate", "Reviewed requests"),
                          [(arm, len(items), original_short["requests"])
                           for arm, items in original_short["meaning_adequate"].items()])
    training = table(("Stage", "Updates", "Group IDs", "Exposures", "Run seconds"),
                     [(name, stage["training"]["updates"], stage["training"]["groups"],
                       stage["training"]["exposures"], f'{stage["seconds"]:.1f}')
                      for name, stage in stages.items() if stage.get("training")])
    render(DASHBOARD / f"{IDENTIFIER}.html", "Translation Teacher session",
           f"The full 30-minute CUDA session used {decision['reference']} as its reference.", [
               ("Teacher review of meaning", frozen),
               ("Frozen original text by language direction",
                table(("Arm", "Direction", "Cases", "Character similarity", "Literal token failures"), by_direction)),
               ("Context on new ambiguous words", context),
               ("Original abbreviated titles", abbreviations),
               ("CUDA training", training),
               ("Paired measurements",
                table(("Stage", "Arm", "Cases", "Character similarity", "Literal token failures"), scores)),
               ("Review", "<pre style='white-space:pre-wrap'>" + escape(args.review.read_text()) + "</pre>"),
           ])
    render(DASHBOARD / "index.html", "Context-aware translation", "Task version 0.1.0. Experimental checkpoints.", [
        ("Latest session", f'<a href="{IDENTIFIER}.html">Full half-hour CUDA session</a>'),
        ("Frozen original passages", frozen),
        ("Earlier session", '<a href="teacher-translation-1h-20261202.html">Previous CUDA session</a>'),
    ])
    prep = prepare(TASK)
    state = prep["state"]
    rel = output.relative_to(ROOT).as_posix()
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != IDENTIFIER]
    state["sessions"].append({"id": IDENTIFIER, "status": "completed", "record": rel})
    state["experiments"] = [entry for entry in state["experiments"] if entry["receipt"] != rel]
    state["experiments"].extend({"stage": name, "receipt": rel} for name in stages)
    state["evaluations"] = [entry for entry in state["evaluations"] if entry != rel] + [rel]
    state["checkpoints"] = [entry for entry in state["checkpoints"] if f"/{IDENTIFIER}/" not in entry["checkpoint"]]
    state["checkpoints"].extend(entry["training"] for entry in stages.values() if entry.get("training"))
    if decision.get("general_checkpoint"):
        state["best_experimental_checkpoint"] = decision["general_checkpoint"]
        state["best_experimental_prompt"] = decision.get("general_prompt", "plain")
    if decision.get("context_candidate"):
        state["context_experimental_candidate"] = {**decision["context_candidate"], "evaluation": rel}
    if decision.get("short_title_candidate"):
        state["short_title_experimental_candidate"] = {**decision["short_title_candidate"], "evaluation": rel}
    state["next_steps"] = decision["next_steps"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = prep[key]
    write_state(TASK / "TASK_STATE.json", state)
    index = read_json(ROOT / "PROJECT_INDEX.json")
    index["tasks"]["translation"].update(latest_session=IDENTIFIER)
    write_json(ROOT / "PROJECT_INDEX.json", index)
    print(output)


if __name__ == "__main__":
    main()
