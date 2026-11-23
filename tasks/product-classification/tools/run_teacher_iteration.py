"""Run the one experiment specified by the active Teacher and stop at its review checkpoint."""

import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from time import monotonic

from long_trial import BUNDLE, ROOT, TASK, page
from framework.experiments.runner import now, run
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify


def review_interval(prepared):
    authorized = prepared.get("authorized_review_interval_seconds", 900)
    if type(authorized) is not int or authorized < 65:
        raise ValueError("Expected an authorized session review interval in seconds")
    return authorized


def verified_frozen_inputs(prepared, revision, session_id, round_number):
    checksums = dict(prepared["frozen_inputs"])
    if revision is None:
        return checksums
    filename = f"{session_id}-task-definition-revision.json"
    receipt = TASK / "experiments/sessions" / filename
    if digest(receipt) != revision["sha256"]:
        raise ValueError("The reviewed task definition change receipt differs")
    accepted = read_json(receipt)
    name = (TASK / "TASK_SPEC.md").relative_to(ROOT).as_posix()
    if (accepted["session"] != session_id or accepted["effective_from_round"] > round_number
            or accepted["previous_sha256"] != checksums[name] or accepted["version"] != revision["version"]
            or accepted["previous_results_comparable"] is not True):
        raise ValueError("The reviewed task definition change does not apply to this comparison")
    for label in ("previous", "current"):
        versioned_copy = receipt.parent / f"{session_id}-task-definition-{label}.md"
        if digest(versioned_copy) != accepted[f"{label}_sha256"]:
            raise ValueError(f"The archived {label} task definition differs")
    checksums[name] = accepted["current_sha256"]
    return checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    args = parser.parse_args()
    config = read_json(args.configuration)
    session_id = identifier(config["session"])
    index = config["round"]
    folder = ROOT / ".artifacts" / session_id
    progress_path = folder / "progress.json"
    progress = read_json(progress_path)
    if progress.get("mode") != "teacher_review":
        raise ValueError("Expected a Teacher-reviewed session")
    if index != len(progress["rounds"]) + 1:
        raise ValueError("Configuration is out of sequence")
    if progress["rounds"] and not progress["rounds"][-1].get("teacher_review"):
        raise ValueError("Complete the previous Teacher review before starting this run")
    budget = progress["budget_seconds"]
    session_end = datetime.fromisoformat(progress["scheduled_end"])
    archive = TASK / "experiments/sessions" / f"{session_id}-start.json"
    prepared = read_json(archive)
    interval = review_interval(prepared)
    maximum = interval - 5
    run_limit = config.get("max_run_seconds", maximum)
    if type(run_limit) is not int or not 60 <= run_limit <= maximum:
        raise ValueError(f"A bounded experiment must allow between 60 and {maximum} seconds")
    available = (session_end - datetime.now(timezone.utc)).total_seconds()
    if available < run_limit + 5:
        raise TimeoutError("The requested interval exceeds the remaining session time")
    state = read_json(TASK / "TASK_STATE.json")
    definition = state.get("active_session", {}).get("task_definition_revision")
    if config.get("task_definition_revision") != definition:
        raise ValueError("Record the reviewed task definition before dispatching the experiment")
    for name, checksum in verified_frozen_inputs(prepared, definition, session_id, index).items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Frozen comparison input changed: {name}")

    reference = read_json(BUNDLE / "model/reference.json")
    if config.get("use_bundle_model"):
        bundle = ROOT / ".artifacts/releases" / TASK.name / identifier(config["bundle"])
        sealed = verify(bundle)
        reference = read_json(bundle / "model/reference.json")
        model_pin = {key: reference[key] for key in ("source", "revision")}
        if (digest(bundle / "manifest.json") != config["reference"]["manifest_sha256"]
                or reference not in sealed["models"] or config["models"] != [model_pin]
                or not (ROOT / reference["download_path"]).resolve().is_relative_to(ROOT / ".artifacts/models")):
            raise ValueError("The experiment model must match the explicit sealed bundle and approved model pin")
    spec_path = folder / f"spec-{index:02}.json"
    wall_deadline = min(session_end, datetime.now(timezone.utc) + timedelta(seconds=run_limit))
    write_json(spec_path, {**config, "wall_deadline": wall_deadline.isoformat()})
    worker = config.get("worker", "long_trial.py")
    if worker not in {"long_trial.py", "streaming_trial.py", "train_adapter_trial.py", "adapter_checkpoint_trial.py",
                      "native_coverage_trial.py", "archive_trial.py", "breadth_trial.py",
                      "native_ingestion_trial.py", "integrated_trial.py", "retrieval_trial.py", "batch_trial.py",
                      "machine_bundle_trial.py", "resolver_profile_trial.py", "archive_group_trial.py",
                      "embedding_trial.py", "supplier_annotation_trial.py", "review_replay_trial.py",
                      "cross_source_sample_trial.py", "stratified_supplier_trial.py",
                      "materialize_stratified_sample.py", "variant_synthesis_trial.py",
                      "gated_adapter_replay_trial.py", "deterministic_replay_trial.py",
                      "sample_variant_eligibility.py", "entailment_data_trial.py", "binary_support_trial.py",
                      "binary_support_replay.py", "contrastive_retrieval_trial.py", "archive_normalization_trial.py",
                      "tabular_archive_sampling_trial.py", "score_diagnostics_trial.py", "choice_prior_trial.py",
                      "xml_context_inventory_trial.py", "xml_group_variant_inventory_trial.py",
                      "native_risk_review_trial.py", "shortlisted_training_trial.py",
                      "catalog_alias_inventory_trial.py", "retrieval_stability_trial.py", "decision_route_trial.py",
                      "route_fallback_trial.py", "legacy_confirmation_trial.py", "catalog_family_embedding_trial.py",
                      "natural_evidence_audit_trial.py", "qualifier_replay_trial.py",
                      "certified_hardware_sample_trial.py", "portable_release_trial.py", "shortlist_ceiling_trial.py",
                      "category_phrase_trial.py", "compatibility_package_scope_trial.py", "evidence_reuse_trial.py",
                      "material_catalog_inventory_trial.py", "hierarchy_error_trial.py", "family_choice_trial.py",
                      "powered_tool_source_trial.py", "model_startup_trial.py", "role_confirmation_trial.py",
                      "catalog_evidence_gap_trial.py", "margin_transfer_trial.py", "catalog_branch_trial.py",
                      "model_artifact_trial.py", "role_contrast_audit_trial.py", "role_contrast_trial.py",
                      "role_curriculum_trial.py", "catalog_label_trial.py", "source_pool_evidence_trial.py",
                      "source_pool_specificity_trial.py", "source_shaped_curriculum_trial.py",
                      "source_pool_review_draw.py", "source_family_retrieval_trial.py",
                      "source_scale_verification_trial.py", "selective_adapter_trial.py",
                      "selective_support_trial.py", "entailment_quality_trial.py",
                      "family_reserve_classification_trial.py", "matched_entailment_data_trial.py",
                      "open_query_retrieval_trial.py", "open_query_rescue_trial.py",
                      "binary_shortlist_rerank_trial.py", "qualified_query_data_trial.py", "binary_prefill_trial.py",
                      "source_failure_partition_trial.py", "source_retrieval_ceiling_trial.py",
                      "native_review_freeze_trial.py", "learned_review_threshold_trial.py",
                      "source_training_calibration_trial.py", "source_training_receipt_trial.py",
                      "source_training_variant_trial.py",
                      "batch_choice_benchmark_trial.py", "natural_choice_inventory_trial.py",
                      "source_kind_retrieval_trial.py", "source_wide_review_trial.py", "source_route_replay_trial.py",
                      "source_pair_adjudication_trial.py", "position_balanced_release_trial.py",
                      "position_balanced_fidelity_trial.py", "position_balanced_benchmark_trial.py",
                      "position_balanced_profile_trial.py", "shared_choice_prefill_trial.py", "cached_role_runtime_trial.py",
                      "full_shortlist_prefix_trial.py", "shortlist_margin_replay_trial.py",
                      "shortlist_prefix_confirmation_trial.py", "paired_choice_curriculum_trial.py",
                      "paired_choice_fit_trial.py", "paired_choice_evaluation_trial.py",
                      "paired_option_withholding_trial.py", "paired_review_gate_trial.py",
                      "paired_review_runtime_trial.py", "learned_review_release_trial.py",
                      "learned_review_bundle_fidelity_trial.py", "learned_review_broad_trial.py",
                      "learned_review_broad_aggregate.py", "review_veto_replay_trial.py", "source_template_profile_trial.py",
                      "source_template_retrieval_trial.py", "direct_role_consensus_trial.py"}:
        raise ValueError(f"Unknown Teacher experiment worker: {worker}")
    hash_seed = config.get("python_hash_seed", 0)
    if type(hash_seed) is not int or not 0 <= hash_seed < 2 ** 32:
        raise ValueError("Expected a fixed Python process hash seed")
    os.environ["PYTHONHASHSEED"] = str(hash_seed)
    command = ["{python}", "-B", f"tools/{worker}", "--spec", str(spec_path),
               "--model-dir", "{root}/" + reference["download_path"], "--deadline", str(monotonic() + run_limit)]
    report_path = TASK / "deliverables/CurrentState" / f"session-{session_id}.html"
    progress.update(status="running", phase=f"Run {index} · {config['hypothesis']}", updated_at=now())
    write_json(progress_path, progress)
    page(report_path, progress)
    result = None
    try:
        result = run(TASK, {**config, "command": command}, session_id, budget_seconds=budget, review_seconds=interval,
                     authorized_budget_seconds=prepared["authorized_budget_seconds"], run_limit_seconds=run_limit,
                     wall_deadline=wall_deadline)
    finally:
        snapshot = folder / f"result-{index:02}.json"
        measured = read_json(snapshot) if snapshot.exists() else {
            "round": index, "hypothesis": config["hypothesis"], "metrics": {}, "status": "unmeasured",
        }
        if result is None:
            journal = TASK / "experiments/runs" / f"{config['id']}.json"
            result = read_json(journal) if journal.exists() else {}
        if measured["status"] == "running" and result.get("status") != "completed":
            measured["status"] = "interrupted"
        measured.update(
            reference=config["reference"], challenger=config["challenger"], synthetic=config["synthetic"],
            audit=config["audit"], runtime_seconds=result.get("elapsed_seconds", 0),
            journal_status=result.get("status", "unmeasured"),
        )
        diagnostics = folder / f"diagnostics-{index:02}.jsonl"
        if diagnostics.exists():
            measured["diagnostics"] = {"path": diagnostics.relative_to(ROOT).as_posix(), "sha256": digest(diagnostics)}
        progress["rounds"].append(measured)
        progress.update(status="awaiting_teacher_review", phase=f"Run {index} is ready for Teacher review", updated_at=now())
        write_json(progress_path, progress)
        page(report_path, progress)
    print(f"Run {index} finished. Teacher review required.", flush=True)


if __name__ == "__main__":
    main()
