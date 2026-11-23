"""Fit one bounded LFM3 adapter and persist its actual training progress."""

import argparse
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
import subprocess
import sys

from adapter_trials import verified_adapter_directory
from choice_fit_state import FIT_STATE
from long_trial import ROOT, TASK, page
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from reviewed_training_mix import private_training_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    controls = spec["training"]
    name = controls["dataset"]
    if Path(name).name != name or Path(name).suffix != ".jsonl":
        raise ValueError("Invalid training dataset filename")
    folder = args.spec.parent
    progress = read_json(folder / "progress.json")
    private = controls.get("reviewed_natural_mix")
    if private:
        dataset = private_training_dataset(folder, controls, progress)
    else:
        dataset = TASK / "datasets/syntheticdata" / name
    if digest(dataset) != controls["sha256"]:
        raise ValueError("Training dataset fingerprint changed")

    number = spec["round"]
    output = folder / f"adapter-{number:02}"
    file = output / "progress.json"
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "running",
        "started_at": now(), "metrics": {},
    }

    def checkpoint(phase):
        result.update(phase=phase, updated_at=now())
        if file.is_file():
            stats = read_json(file)
            result["device"] = stats["device"]
            result["training_progress"] = {
                "steps": stats["steps"], "completed": len(stats["history"]),
                "first_loss": stats["history"][0]["loss"], "last_loss": stats["history"][-1]["loss"],
                "records": stats["training_records"], "parameters": stats["trainable_parameters"],
                "targets": stats.get("targets", {}), "training_offset": stats.get("training_offset", 0),
            }
            if stats.get("withhold_expected_every"):
                result["training_progress"].update(withhold_expected_every=stats["withhold_expected_every"],
                                                   unique_examples=stats["unique_examples"],
                                                   unique_groups=stats["unique_groups"])
                if stats.get("withhold_distinct"):
                    result["training_progress"]["withhold_distinct"] = True
            if stats.get("target_gap"):
                result["training_progress"]["target_gap"] = stats["target_gap"]
            if stats.get("lora_geometry"):
                result["training_progress"]["lora_geometry"] = stats["lora_geometry"]
            if stats.get("fit_state"):
                result["training_progress"]["fit_state"] = stats["fit_state"]
            if stats.get("branch_targets"):
                result["training_progress"]["branch_targets"] = stats["branch_targets"]
            if stats.get("role_contrast"):
                result["training_progress"]["role_contrast"] = stats["role_contrast"]
            if stats.get("order_consistency"):
                result["training_progress"]["order_consistency"] = stats["order_consistency"]
            if stats.get("matched_entailment"):
                result["training_progress"]["matched_entailment"] = stats["matched_entailment"]
            if stats.get("query_scope"):
                result["training_progress"]["query_scope"] = stats["query_scope"]
            if private:
                result["training_progress"]["reviewed_natural_examples"] = stats["reviewed_natural_examples"]
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    objectives = {"candidate_choice": "tools/train.py", "candidate_entailment": "tools/train.py",
                  "catalog_branch": "tools/train.py",
                  "sold_item_query": "tools/train_query.py", "catalog_embedding": "tools/train_retrieval_adapter.py"}
    objective = controls.get("objective", "candidate_choice")
    if objective not in objectives:
        raise ValueError("Unknown experimental training objective")
    if private and (objective != "candidate_choice" or controls.get("deployment_search") != "sealed_role"):
        raise ValueError("Reviewed source evidence is registered only for the sealed role choice experiment")
    if objective == "catalog_branch" and controls.get("deployment_search") != "sealed_machine":
        raise ValueError("A branch fit requires the sealed parser and catalog")
    command = [
        sys.executable, "-B", objectives[objective], "--model-dir", str(args.model_dir), "--dataset", str(dataset),
        "--output", str(output), "--steps", str(controls["steps"]), "--seed", str(controls["seed"]),
        "--learning-rate", str(controls["learning_rate"]), "--retrieval", controls["retrieval"],
        "--deadline", str(args.deadline), "--wall-deadline", spec["wall_deadline"],
    ]
    if private:
        command.extend(("--reviewed-natural-manifest-sha256", controls["manifest_sha256"]))
    if objective == "sold_item_query":
        command.extend(("--natural-every", str(controls.get("natural_every", 2))))
        if scope_every := controls.get("authored_scope_every"):
            bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
            command.extend(("--authored-scope-every", str(scope_every), "--bundle", str(bundle),
                            "--bundle-sha256", spec["reference"]["manifest_sha256"]))
    elif objective == "candidate_entailment":
        bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
        command.extend(("--objective", objective, "--bundle", str(bundle),
                        "--natural-every", str(controls.get("natural_every", 0))))
    elif objective == "catalog_embedding":
        bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
        command.extend(("--bundle", str(bundle), "--natural-every", str(controls["natural_every"]),
                        "--token-limit", str(controls["token_limit"]), "--temperature", str(controls["temperature"])))
        if unit := controls.get("embedding_unit"):
            command.extend(("--embedding-unit", unit, "--bundle-sha256", spec["reference"]["manifest_sha256"]))
    elif controls.get("deployment_search"):
        command.extend(("--deployment-search", controls["deployment_search"],
                        "--natural-every", str(controls.get("natural_every", 0))))
        if controls["deployment_search"] in {"sealed_series", "sealed_xml", "sealed_machine", "sealed_role"}:
            bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
            command.extend(("--bundle", str(bundle), "--bundle-sha256", spec["reference"]["manifest_sha256"]))
        if objective == "catalog_branch":
            command.extend(("--objective", objective))
    if resume := controls.get("resume"):
        previous = resume["adapter"]
        offset = resume["training_offset"]
        repeats_withheld = controls.get("withhold_expected_every") and not controls.get("withhold_distinct")
        if (objective != "candidate_choice" or previous["dataset_sha256"] != controls["sha256"]
                or offset < previous["steps"] or repeats_withheld):
            raise ValueError("A continued choice-training segment requires the same dataset and a distinct sample range")
        source = verified_adapter_directory(ROOT, previous)
        command.extend(("--adapter-path", str(source), "--training-offset", str(offset)))
        optimizer_mode = resume.get("optimizer", "fresh")
        if optimizer_mode == "continue" and FIT_STATE in previous["files"]:
            command.extend(("--restore-fit-state", str(source / FIT_STATE)))
        elif optimizer_mode != "fresh":
            raise ValueError("Continue requires the exact original optimizer checkpoint")
        result["resumed_from"] = {**resume, "optimizer": optimizer_mode}
    if controls.get("retain_fit_state"):
        if objective != "candidate_choice":
            raise ValueError("Optimizer persistence is available for supervised choice fitting")
        command.append("--retain-fit-state")
    if controls.get("withhold_expected_every"):
        if objective != "candidate_choice":
            raise ValueError("Option withholding requires supervised choice training")
        command.extend(("--withhold-expected-every", str(controls["withhold_expected_every"])))
    if controls.get("withhold_distinct"):
        if not controls.get("withhold_expected_every"):
            raise ValueError("Distinct withholding requires an explicit interval")
        command.append("--withhold-distinct")
    if target_gap := controls.get("target_gap"):
        if objective != "candidate_choice" or set(target_gap) != {"weight", "supported", "abstain"}:
            raise ValueError("Target margins require the supervised choice recipe and all three controls")
        command.extend(("--target-gap-weight", str(target_gap["weight"]),
                        "--positive-target-gap", str(target_gap["supported"]),
                        "--abstain-target-gap", str(target_gap["abstain"])))
    if paired := controls.get("counterfactual"):
        required = {"weight", "gap", "every"}
        if objective != "candidate_choice" or not required <= paired.keys() or paired.keys() - required - {"review_weight"}:
            raise ValueError("Counterfactual training requires supervised choice controls")
        command.extend(("--counterfactual-weight", str(paired["weight"]),
                        "--counterfactual-gap", str(paired["gap"]),
                        "--counterfactual-every", str(paired["every"])))
        if "review_weight" in paired:
            command.extend(("--counterfactual-review-weight", str(paired["review_weight"])))
    if role := controls.get("role_contrast"):
        if objective != "candidate_choice" or set(role) != {"weight", "gap", "every"}:
            raise ValueError("Role contrast fitting requires supervised choices and all three controls")
        command.extend(("--role-weight", str(role["weight"]), "--role-gap", str(role["gap"]),
                        "--role-every", str(role["every"])))
    if order := controls.get("order_consistency"):
        if objective != "candidate_choice" or set(order) != {"weight", "every"}:
            raise ValueError("Option order consistency requires the supervised choice recipe")
        command.extend(("--order-consistency-weight", str(order["weight"]),
                        "--order-consistency-every", str(order["every"])))
    if entailment := controls.get("matched_entailment"):
        if objective != "candidate_entailment" or set(entailment) != {"control_every", "gap", "weight"}:
            raise ValueError("Matched entailment requires the supervised support objective and explicit controls")
        command.extend(("--matched-entailment-controls", str(entailment["control_every"]),
                        "--matched-entailment-gap", str(entailment["gap"]),
                        "--matched-entailment-weight", str(entailment["weight"])))
    if geometry := controls.get("lora_geometry"):
        if (objective != "candidate_choice" or controls.get("resume")
                or not {"rank", "attention_layers"} <= geometry.keys()
                or geometry.keys() - {"rank", "attention_layers", "feed_forward_layers"}):
            raise ValueError("An experimental LoRA geometry needs a fresh supervised choice fit")
        command.extend(("--lora-rank", str(geometry["rank"]), "--lora-attention-layers",
                        *map(str, geometry["attention_layers"])))
        if layers := geometry.get("feed_forward_layers"):
            command.extend(("--lora-feed-forward-layers", *map(str, layers)))
    checkpoint("Loading the verified LFM3 checkpoint for training")
    with subprocess.Popen(command, cwd=TASK) as trainer:
        while trainer.poll() is None:
            try:
                trainer.wait(timeout=4)
            except subprocess.TimeoutExpired:
                checkpoint("Updating the LoRA adapter")
        result["exit_code"] = trainer.returncode

    stats = read_json(file) if file.is_file() else None
    finished = len(stats["history"]) if stats else 0
    destination = output / f"step-{finished:03}"
    if finished and destination.is_dir():
        result["adapter"] = {
            "path": destination.relative_to(ROOT).as_posix(),
            "files": {part.name: digest(part) for part in sorted(destination.iterdir()) if part.is_file()},
            "dataset_sha256": controls["sha256"],
            "steps": finished,
        }
    usage = getrusage(RUSAGE_CHILDREN).ru_maxrss
    result.update(
        finished_at=now(), peak_process_rss_bytes=usage * (1 if sys.platform == "darwin" else 1024),
        status="measured" if "adapter" in result and finished == controls["steps"] else
        "partial" if "adapter" in result else "unmeasured",
    )
    checkpoint("Saved the weight-training results for Teacher review")
    if result["exit_code"]:
        raise SystemExit(result["exit_code"])


if __name__ == "__main__":
    main()
