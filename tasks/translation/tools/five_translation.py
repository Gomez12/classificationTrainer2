"""Run one bounded CUDA training or matched translation evaluation."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from peft import PeftModel
from experiment import (ROOT, TASK, digest, evaluate, prompt, read_json, read_rows, summarize, torch,
                        train, verified_checkpoint, write_json)
from five_baseline import cache_path, fingerprint, persist, reused
from five_model import load
from full30 import originals

SESSION = TASK / "assets/sessions/teacher-translation-5h-20261202"
HISTORY = TASK / "assets/sessions/teacher-translation-full30-20261202"


def verified_stage(name, session=SESSION):
    if not name.replace("-", "").isalnum():
        raise ValueError("Invalid adapter identifier")
    receipt = read_json(session / f"{name}.json")["training"]
    path = ROOT / receipt["checkpoint"]
    for name, expected in receipt["files"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Changed adapter artifact: {name}")
    return path


def balanced_subset(rows):
    return [row for index, row in enumerate(rows) if (index % 12 - (index // 12) * 3) % 12 < 3]


def panel_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        columns = csv.DictReader(stream, delimiter="\t").fieldnames
    if "source" in columns and "text" in columns:
        from context_check import cases

        return list(cases(path))
    return originals(path) if "source" in columns else balanced_subset(list(read_rows(path)))


def fit_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if "negative_reference" in reader.fieldnames:
            for row in reader:
                if row["negative_reference"] == row["reference"] or not row["negative_reference"]:
                    raise ValueError(f"Invalid translation preference: {row['group']}")
                if row["sourcelanguage"] == row["targetlanguage"] or not row["text"] or not row["reference"]:
                    raise ValueError(f"Invalid directed row: {row['group']}")
                yield row
            return
        if "sourcelanguage" in reader.fieldnames:
            for row in reader:
                if row["sourcelanguage"] == row["targetlanguage"] or not row["text"] or not row["reference"]:
                    raise ValueError(f"Invalid bilingual row: {row['group']}")
                yield row
                yield {**row, "sourcelanguage": row["targetlanguage"], "targetlanguage": row["sourcelanguage"],
                       "text": row["reference"], "reference": row["text"]}
            return
    yield from read_rows(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--fit", type=Path, action="append", default=[])
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--parent", default="expanded")
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--reference-stage")
    parser.add_argument("--hint-terms", type=Path)
    parser.add_argument("--model", choices=("instruct", "base"), default="instruct")
    parser.add_argument("--rank", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=650)
    parser.add_argument("--batch-size", type=int, choices=(4, 8, 16, 24), default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--preference-weight", type=float, default=0.35)
    parser.add_argument("--amp-adapters", action="store_true")
    parser.add_argument("--eval-batch", type=int, choices=(1, 4, 8), default=1)
    args = parser.parse_args()
    session = args.session.resolve()
    if not session.is_relative_to(TASK / "assets/sessions"):
        raise ValueError("The session must be task-local")
    if not args.name.replace("-", "").isalnum() or (session / f"{args.name}.json").exists():
        raise ValueError("Specify a new stage identifier")
    if args.parent == "fresh" and (not args.fit or args.batch_size <= 4):
        raise ValueError("A fresh adapter requires fitting with the compact training path")
    started = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    deadline = datetime.fromisoformat(read_json(session / "window.json")["end"])
    available = (deadline - datetime.now(timezone.utc)).total_seconds()
    if available < 120:
        raise ValueError("Insufficient time for a bounded run")
    paths = [path.resolve() for path in (*args.fit, *args.panel)]
    if args.hint_terms:
        paths.extend((args.hint_terms.resolve(), TASK / "deliverables/agenttrained/runtime/terminology.py"))
        if args.eval_batch != 1 or args.fit:
            raise ValueError("Terminology hints are an independent sequential decoding probe")
    if any(not path.is_relative_to(TASK) for path in paths):
        raise ValueError("All experiment data must be task-local")
    panels = {path.stem: panel_rows(path) for path in args.panel}
    if not all(panels.values()):
        raise ValueError("Each evaluation panel requires entries")
    data = [row for path in args.fit for row in fit_rows(path)]
    if any("negative_reference" in row for row in data) and (
        args.batch_size <= 4 or not 0 < args.preference_weight <= 1
    ):
        raise ValueError("Preference fitting needs the compact trainer and a weight in (0, 1]")
    if args.amp_adapters and args.batch_size <= 4:
        raise ValueError("Mixed precision requires the compact trainer")
    if not 0 <= args.seed <= 2**32 - 1 or (data and args.batch_size <= 4 and args.seed != 31):
        raise ValueError("A custom seed in the unsigned 32-bit range requires the compact trainer")
    if {row["group"] for row in data} & {row["group"] for rows in panels.values() for row in rows}:
        raise ValueError("Evaluation groups intersect training")
    torch.manual_seed(args.seed)
    instruct_config = TASK / "experiments/configs/lfm3-1.7b.json"
    config = instruct_config if args.model == "instruct" else instruct_config.with_name("lfm3-1.7b-base.json")
    baseline_config = config if args.reference_stage else instruct_config
    tools = ("experiment.py", "five_train.py", "five_decode.py", "five_model.py", "five_baseline.py",
             "five_adapter.py", "context_check.py", "full30_context.py", "five_preference_loss.py")
    inputs = {
        path.relative_to(ROOT).as_posix(): digest(path)
        for path in (*paths, config, baseline_config, Path(__file__), *(TASK / "tools" / name for name in tools))
    }
    baseline = verified_stage(args.reference_stage) if args.reference_stage else verified_checkpoint("expanded")
    model_path = ROOT / read_json(config)["download_path"]
    if args.reference_stage and Path(read_json(baseline / "adapter_config.json")["base_model_name_or_path"]) != model_path:
        raise ValueError("The reference adapter was trained for a different base model")
    checkpoint = None
    if args.parent != "fresh":
        if args.parent == "expanded":
            checkpoint = verified_checkpoint("expanded")
        else:
            parent_session = session if (session / f"{args.parent}.json").is_file() else SESSION
            checkpoint = verified_stage(args.parent, parent_session)
        if Path(read_json(checkpoint / "adapter_config.json")["base_model_name_or_path"]) != model_path:
            raise ValueError("The initial adapter was trained for a different base model")
    reference, tokenizer, base = load(config)
    if data:
        available = (deadline - datetime.now(timezone.utc)).total_seconds()
        cutoff = perf_counter() + min(args.seconds, available - 110)
        output = session / f"lora-{args.name}"
        if args.batch_size > 4:
            from five_train import fit

            model, training = fit(base, tokenizer, data, cutoff, args.epochs, output, checkpoint,
                                  args.batch_size, args.learning_rate, args.rank, args.preference_weight,
                                  args.amp_adapters, args.seed)
        else:
            model, training = train(base, tokenizer, data, cutoff, args.epochs, output, initial=checkpoint)
    else:
        model = PeftModel.from_pretrained(base, checkpoint, adapter_name="candidate").eval()
        training = None
    predictions, results, decoding = {}, {}, {}
    fast_evaluation = args.eval_batch > 1
    candidate_prompt = prompt
    hinted = {}
    if args.hint_terms:
        import sys

        sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
        from terminology import load_terms, with_terms

        terms = load_terms(args.hint_terms)
        hinted = {
            name: sum(with_terms(row, terms) != row for row in rows)
            for name, rows in panels.items()
        }
        candidate_prompt = lambda tokenizer, row: prompt(tokenizer, with_terms(row, terms))

    def run_panel(arm, name, rows):
        if not fast_evaluation:
            return evaluate(model, tokenizer, rows, prompt_builder=candidate_prompt if arm == "candidate" else prompt,
                            max_new_tokens=140)
        from five_decode import batch_decode, compare

        sample = rows[:args.eval_batch]
        outputs, check = compare(model, tokenizer, sample, args.eval_batch, 140)
        decoding[f"{name}/{arm}"] = check
        if check["identical"] == len(sample):
            return [*outputs["batched"], *batch_decode(model, tokenizer, rows[len(sample):], args.eval_batch, 140)]
        return [*outputs["sequential"], *evaluate(model, tokenizer, rows[len(sample):], max_new_tokens=140)]

    for name, rows in panels.items():
        predictions[name] = {"candidate": run_panel("candidate", name, rows)}
    baseline_fingerprint = fingerprint(baseline_config, baseline, args.eval_batch, 140)
    cache_dir = session / "baseline-predictions"
    cached = {}
    pending = {}
    for name, rows in panels.items():
        path = cache_path(cache_dir, baseline_fingerprint, rows)
        outputs = reused(path)
        if outputs is None:
            pending[name] = path
        else:
            cached[name] = path.name
            predictions[name]["expanded"] = outputs
    if pending:
        if config != baseline_config:
            del model, base, tokenizer
            torch.cuda.empty_cache()
            _, tokenizer, base = load(baseline_config)
            model = PeftModel.from_pretrained(base, baseline, adapter_name="expanded").eval()
        else:
            model.load_adapter(baseline, adapter_name="expanded")
            model.set_adapter("expanded")
        for name, path in pending.items():
            outputs = run_panel("expanded", name, panels[name])
            persist(path, args.name, outputs)
            predictions[name]["expanded"] = outputs
    context_checks = {}
    for name, panel in panels.items():
        results[name] = {arm: summarize(data) for arm, data in predictions[name].items()}
        if "accepted_terms" in panel[0]:
            from full30_context import audit_sentence

            context_checks[name] = {arm: audit_sentence(data) for arm, data in predictions[name].items()}
    write_json(session / f"{args.name}-outputs.json", predictions)
    write_json(session / f"{args.name}.json", {
        "stage": args.name, "parent": args.parent, "training": training, "results": results,
        "model": reference["id"], "seconds": perf_counter() - started, "started_at": started_at,
        "decoding_equivalence": decoding,
        "context_checks": context_checks,
        "baseline_decode_fingerprint": baseline_fingerprint, "baseline_cache_hits": cached,
        "reference_stage": args.reference_stage or "expanded",
        "hint_terms": args.hint_terms.resolve().relative_to(ROOT).as_posix() if args.hint_terms else None,
        "hinted_requests": hinted,
        "fit_files": [p.resolve().relative_to(ROOT).as_posix() for p in args.fit],
        "inputs": inputs,
        "gpu": torch.cuda.get_device_name(), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    for name, arms in results.items():
        print(name, {arm: {k: v for k, v in score.items() if k != "directions"}
                     for arm, score in arms.items()}, flush=True)


if __name__ == "__main__":
    main()
