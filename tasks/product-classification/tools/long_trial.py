"""Evaluate a paired retrieval policy within one 15-minute Teacher interval."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
from html import escape
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from title_trial import BUNDLE, PROTOTYPE, ROOT, TASK, compat, predicted, quality
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify
from framework.reporting.html import bullets, render, table
from dashboard import breadth_evidence, profiled_supplier_inputs, retrieval_evidence, standalone_coverage_table
from denim_identity import denim_trouser_candidate
from fabric_qualifiers import qualified_fabric_candidate
from footwear_grade_spacing import footwear_host_in_title, unicode_footwear_candidate
from footwear_search import GEOMETRY
from garment_primary import primary_garment_candidate
from golden_inputs import supplier_products
from long_search import classify
from maintenance_compounds import compound_maintenance_candidate
from maintenance_title import title_maintenance_candidate
from native_review import read_native_review
from recorded_reference import read_recorded_reference
from runtime.classifier import Classifier
from runtime.ingest import Product, safe_parse
from workwear_names import workwear_name_candidate


PLANS = TASK / "experiments/candidates/long-session"
REPLAY = ROOT / ".artifacts/dirty-inputs-20261118/classified-records.jsonl"
DEV_AUDIT = PROTOTYPE / "audit.tsv"
HOLDOUT = PLANS / "holdout.tsv"
SYNTHETIC = TASK / "datasets/checkdata/goldensynthetic"


def paired_counts(before, after, count, total):
    if total not in after or not after[total]:
        return "—"
    old = f"{before.get(count, 0)}/{before[total]}" if before.get(total) else "—"
    return f"{old} → {after.get(count, 0)}/{after[total]}"


def select_synthetic_rows(rows, requested, seed):
    """Select a fixed paired panel while spreading cases across equivalent label groups."""
    eligible = [row for row in rows if row.get("label_status") != "unresolved"]
    if requested is None:
        return eligible
    if requested <= 0:
        raise ValueError("Synthetic panel size must be positive")
    rng = Random(seed)
    rng.shuffle(eligible)
    sources = defaultdict(list)
    for row in eligible:
        sources[row.get("source_profile", "")].append(row)
    featured = [row for source in sorted(sources) if len(sources[source]) <= 10 for row in sources[source]]
    featured_ids = {row["id"] for row in featured}
    selected = featured[:requested]
    selected_ids = {row["id"] for row in selected}
    group_count = Counter(row["group"] for row in selected)
    for row in eligible:
        if len(selected) >= requested:
            break
        if row["id"] not in featured_ids and not group_count[row["group"]]:
            selected.append(row)
            selected_ids.add(row["id"])
            group_count[row["group"]] += 1
    if len(selected) < requested:
        selected.extend(row for row in eligible if row["id"] not in selected_ids)
    return selected[:requested]


def page(report, session, active=None):
    rounds = session["rounds"] + ([active] if active else [])
    interactive = session.get("mode") == "teacher_review"
    review_minutes = session.get("review_interval_seconds", 900) / 60
    budget = (f"{session['budget_seconds'] / 3600:g} hours · review between {review_minutes:g}-minute runs"
              if interactive else "Five hours · twenty 15-minute experimental intervals")
    finished = str(len(session["rounds"])) if interactive else f"{len(session['rounds'])}/20"
    if "complete_comparisons" in session:
        finished = f"{session['complete_comparisons']} fully measured out of {len(session['rounds'])} attempts"
    rows = []
    for item in rounds:
        metrics = item.get("metrics", {})
        before, after = metrics.get("reference", {}), metrics.get("challenger", {})
        base_synthetic = before.get("synthetic", {})
        synthetic = after.get("synthetic", {})
        audit = after.get("audit", {})
        base_audit = before.get("audit", {})
        extra = after.get("extra", {})
        rows.append((
            item["round"], item["hypothesis"], item.get("status", "running"),
            paired_counts(base_synthetic, synthetic, "correct", "eligible"),
            paired_counts(base_synthetic, synthetic, "appropriate_abstentions", "ambiguous"),
            paired_counts(base_audit, audit, "compatible", "cases"),
            paired_counts(base_audit, audit, "different_type", "cases"),
            extra.get("cases", 0), item.get("decision", "Pending"),
        ))
    sections = [
        ("Session", table(("Measure", "Value"), [
            ("Status", session["status"]), ("Budget", budget),
            ("Recorded intervals", finished),
            ("Started / scheduled end (UTC)", f"{session['started_at']} / {session['scheduled_end']}"),
            ("Current action", active.get("phase") if active else session.get("phase", "Preparing")),
            ("Recorded at (UTC)", active["updated_at"] if active else session["updated_at"]),
        ])),
        ("Iteration results", table(("Run", "Hypothesis", "State", "Synthetic exact / eligible", "Appropriate synthetic abstention",
                                     "Matching product types", "Different product types", "Extra records", "Decision"), rows)),
        ("Evidence", "<p>The frozen synthetic benchmark uses Teacher-authored level-4 labels. "
                     "Reviews of actual supplier articles use provisional level-4 labels or broad product types. "
                     "Standalone outcome coverage counts issued labels and reviews without an accuracy estimate.</p>"),
    ]
    if preparation := session.get("preparation"):
        sections.insert(1, ("Starting state and changes", table(("Field", "Observation"), list(preparation.items()))))
    if interactive:
        reviews = [item for item in session["rounds"] if item.get("teacher_review")]
        if reviews:
            sections.append(("Teacher review", table(("Run", "Assessment", "Next experiment"), [
                (item["round"], item["teacher_review"]["assessment"], item["teacher_review"]["next_experiment"])
                for item in reviews
            ])))
    current_comparison = next((item for item in reversed(rounds) if item.get("learned_review_runtime", {}).get("scope")),
                              None)
    if current_comparison:
        measurement = current_comparison["learned_review_runtime"]
        rows = []
        for cohort, result in measurement["scope"].items():
            before, after = result["reference"], result["learned"]
            rows.append((
                cohort.replace("_", " "), after["cases"], measurement["groups"][cohort],
                paired_counts(before, after, "correct", "eligible"),
                paired_counts(before, after, "wrong", "eligible"),
                paired_counts(before, after, "control_review", "control"),
                paired_counts(before, after, "unresolved_issued", "unresolved"),
            ))
        times = measurement["median_seconds"]
        section = (
            "<p>Provisional Teacher references score actual DirtyInput articles. Golden Synthetic cases "
            "score independently authored examples. Figures show the original package followed by the "
            "experimental policy and include only completed pairs.</p>"
            + table(("Cohort", "Paired articles", "Product groups", "Exact / eligible", "Wrong / eligible",
                     "Appropriate review", "Issued with unresolved reference"), rows)
            + f"<p>Median classification time: {times['reference']:.2f} s → {times['learned']:.2f} s "
              f"on {escape(current_comparison['device'])}.</p>"
        )
        sections.insert(2, (f"Run {current_comparison['round']} paired model outcomes", section))
    if profile := next((item.get("source_template_profile") for item in reversed(rounds)
                        if item.get("source_template_profile")), None):
        sections.append(("Training-only repeated evidence profile", table(
            ("Source", "Product groups scanned"),
            [(source, f"{groups:,}") for source, groups in profile["source_groups"].items()]
        )))
    evidence_scans = [item for item in rounds if item.get("source_pool_evidence")]
    if evidence_scans:
        sections.append(("DirtyInput training-pool evidence", table(
            ("Run", "Groups scanned", "Repeated phrase", "Catalog families", "Possible labels", "Verified labels"),
            [(item["round"], f"{scan['counts'].get('groups', 0):,}",
              f"{scan['counts'].get('repeated_phrase', 0):,}", max(scan["families"].values(), default=0),
              f"{sum(count for key, count in scan['counts'].items() if ':' in key):,}", scan["verified_labels"])
             for item in evidence_scans if (scan := item["source_pool_evidence"])])))
    if draw := next((item["source_pool_holdout"] for item in reversed(rounds) if item.get("source_pool_holdout")), None):
        count = sum(draw["selected"].values())
        sections.append(("Blinded DirtyInput evaluation draw",
                         f"<p>{count:,} group representatives selected from {draw['groups_examined']:,} "
                         "reserved groups. Supplier annotations and model outcomes were masked in the draw.</p>"
                         + table(("Export", "Groups selected"), list(draw["selected"].items()))))
    if candidates := next((item["scale_candidate_measurements"] for item in reversed(rounds)
                           if item.get("scale_candidate_measurements")), None):
        sections.append(("Candidate coverage on provisional DirtyInput labels", table(
            ("Search", "Exact leaf offered", "Correct family offered", "New exact options", "Lost exact options"),
            [(name.replace("_", " "), f"{item['exact_offered']} / {item['eligible']}",
              f"{item['family_offered']} / {item['eligible']}", item["newly_offered"], item["previously_offered_lost"])
             for name, item in candidates.items()]) + "<p>These measurements cover retrieval before the model selects a label.</p>"))
    compared = next((item for item in reversed(rounds) if
                     item.get("metrics", {}).get("challenger", {}).get("synthetic_breakdowns")), None)
    if compared:
        reference = compared["metrics"]["reference"]["synthetic_breakdowns"]
        challenger = compared["metrics"]["challenger"]["synthetic_breakdowns"]
        sections.append((f"Run {compared['round']} synthetic breakdown", table(
            ("Stratum", "Exact / eligible", "Classified / eligible", "Appropriate abstention"), [
                (group.replace("/", " · ", 1),
                 paired_counts(reference.get(group, {}), values, "correct", "eligible"),
                 paired_counts(reference.get(group, {}), values, "eligible_classified", "eligible"),
                 paired_counts(reference.get(group, {}), values, "appropriate_abstentions", "ambiguous"))
                for group, values in sorted(challenger.items())
            ],
        )))
    confirmation = session.get("confirmation_summary")
    if confirmation:
        reference = confirmation["metrics"]["reference"]
        challenger = confirmation["metrics"]["challenger"]
        sections.append(("Frozen confirmation cumulative results", table(("Metric", "Reference → challenger"), [
            ("Paired cases", f"{confirmation['records']} / {confirmation['target']}"),
            ("Equivalent groups covered", confirmation["groups"]),
            ("Exact / eligible", paired_counts(reference, challenger, "correct", "eligible")),
            ("Exact / labels issued", paired_counts(reference, challenger, "correct", "eligible_classified")),
            ("Labels issued / eligible", paired_counts(reference, challenger, "eligible_classified", "eligible")),
            ("Appropriate abstention", paired_counts(reference, challenger, "appropriate_abstentions", "ambiguous")),
            ("Mean exact rate across eligible groups",
             f"{reference['equal_group_weight_exact']:.1%} → {challenger['equal_group_weight_exact']:.1%}"
             if reference["equal_group_weight_exact"] is not None else "—"),
        ])))
    benchmarks = session.get("common_cohort_benchmarks", {})
    if benchmarks:
        sections.append(("Standalone releases on the frozen common cohort", table(
            ("Release", "Compared with", "Paired cases", "Exact / eligible", "Appropriate abstentions", "Scope"), [
                (release, value["reference_release_id"], f"{result['records']:,} / {result['target']:,}",
                 paired_counts(result["metrics"]["reference"], result["metrics"]["challenger"], "correct", "eligible"),
                 paired_counts(result["metrics"]["reference"], result["metrics"]["challenger"],
                               "appropriate_abstentions", "ambiguous"), value["status"])
                for release, value in benchmarks.items() if (result := value.get("result"))
            ])))
    latest_ingestion = next((item["ingestion"] for item in reversed(rounds) if item.get("ingestion")), {})
    if latest_ingestion:
        sections.append(("Standalone input processing", table(
            ("File", "Expected", "Base identifiers", "Candidate records", "Candidate identifiers", "Sampled"), [
                (name, item["expected"], item["base_identified"], item["streamed"], item["identified"], item["sampled"])
                for name, item in latest_ingestion.items()
            ])))
    if session.get("source_profile"):
        sections.append(("Profiled DirtyInput inventory", profiled_supplier_inputs(
            session["source_profile"], list(reversed(rounds)),
        )))
    sampling = next((item["source_sampling"] for item in reversed(rounds) if item.get("source_sampling")), None)
    if sampling:
        sections.append(("French DirtyInput group sample", table(("Measure", "Count"), [
            ("Articles read", f"{sampling['articles']:,}"),
            ("Groups traversed", f"{sampling['groups']:,}"),
            ("Groups overlapping the English export", f"{sampling['overlapping_groups']:,}"),
            ("Groups selected for Teacher review", f"{sampling['usable_sample']:,}"),
        ]) + "<p>Sample selection precedes manual labeling and classification.</p>"))
    cross_source = next((item["cross_source_sampling"] for item in reversed(rounds)
                         if item.get("cross_source_sampling")), None)
    if cross_source:
        sections.append(("Cross-format DirtyInput sample", table(
            ("Source", "Format", "Articles read", "Groups read", "Excluded known groups", "New groups sampled"), [
                (name, item["format"], item["counts"].get("articles", 0), item["counts"].get("groups", 0),
                 item["counts"].get("excluded_groups", 0), item["counts"].get("selected_groups", 0))
                for name, item in cross_source.items()
            ])))
    locales = next((item["catalog_language_fallback"] for item in reversed(rounds)
                    if item.get("catalog_language_fallback")), None)
    if locales:
        sections.append(("Catalog-supported language fallback", table(
            ("Panel", "Records", "Initially und", "Assigned language", "Correct known tags", "Wrong known tags",
             "Identical classification and ranking"), [
                (name, scores.get("cases", 0), scores.get("initially_und", 0), scores.get("inferred", 0),
                 f"{scores['reference_correct']} → {scores['challenger_correct']}" if "reference_correct" in scores else "—",
                 f"{scores['reference_wrong']} → {scores['challenger_wrong']}" if "reference_wrong" in scores else "—",
                 scores.get("classification_unchanged", "—"))
                for name, scores in locales.items()
            ]) + "<p>Known tags come from synthetic controls. Native counts record coverage.</p>"))
    sampled_variants = next((item for item in reversed(rounds) if item.get("variant_sampling")), None)
    if sampled_variants:
        sample_rows = []
        for name, source_stats in sampled_variants["variant_sampling"].items():
            counts = source_stats["counts"]
            sample_rows.append((name, format(counts.get("articles", 0), ","),
                                format(counts["applicable_articles"], ",") if "applicable_articles" in counts else "—",
                                counts.get("applicable_groups", "—"), counts.get("selected_eligible", "—"),
                                counts.get("selected_near_control", "—")))
        sections.append(("Native evidence applicability", table(
            ("Source", "Articles read", "Applicable articles", "Applicable groups", "Sampled applicable groups",
             "Sampled near controls"), sample_rows,
        ) + "<p>Applicability counts articles that meet the resolver conditions. Paired measurements track correctness.</p>"))
    sample = next((item for item in reversed(rounds)
                   if item.get("stratified_sampling", {}).get("selected")), None)
    if sample:
        stratified = sample["stratified_sampling"]
        materialized = next((item["source_materialization"] for item in reversed(rounds)
                             if item["round"] > sample["round"] and item.get("source_materialization")), {})
        counts = materialized.get("counts", {})
        sections.append(("Stratified French DirtyInput cohort", table(
            ("Category area", "Selected groups", "Distinct sampling families"), [
                (name.replace("_", " "), row["groups"], row["supplier_hint_families"])
                for name, row in stratified["selected"].items()
            ]) + table(("Measure", "Count"), [
                ("French source groups read", stratified["counts"].get("source_groups_read", 0)),
                ("Source locators recovered", counts.get("matched_locators", "—")),
                ("Usable products", counts.get("selected_records", "—")),
                ("Possible English counterparts excluded", materialized.get("rejected", {}).get("possible_translation", "—")),
            ]) + "<p>Supplier categories determine sampling strata. Teacher references are based on article evidence and the pinned catalog.</p>"))
        if any("selected_family_articles" in row for row in stratified["selected"].values()):
            sections.append(("Article volume in the sampled families", table(
                ("Category area", "Eligible families", "Sampled families", "Articles in sampled families",
                 "Articles in eligible families"), [
                    (name.replace("_", " "), format(row["eligible_family_count"], ","),
                     format(row["selected_family_count"], ","), format(row["selected_family_articles"], ","),
                     format(row["eligible_articles"], ","))
                    for name, row in stratified["selected"].items()
                ],
            ) + "<p>These article counts determine sampling priority. Each sampled family contributes one article for review.</p>"))
    table_sample = next((item["tabular_archive_sampling"] for item in reversed(rounds)
                         if item.get("tabular_archive_sampling", {}).get("selected")), None)
    if table_sample:
        counts = table_sample["counts"]
        sections.append(("Independent supplier table sampling", table(
            ("Measure", "Groups"), [
                ("Distinct source groups", f"{counts['groups']:,}"),
                ("Groups with the same identity in another language export", f"{counts['groups_in_counterpart_archives']:,}"),
                ("Groups outside the counterpart exports", f"{counts['groups_outside_counterpart_archives']:,}"),
            ]) + table(("Catalog branch", "Requested groups", "Selected groups", "Hint families"), [
                (branch, stats["requested"], stats["selected_groups"], stats["selected_hint_families"])
                for branch, stats in table_sample["selected"].items()
            ])))
    annotations = next((item["supplier_annotations"] for item in reversed(rounds)
                        if item.get("supplier_annotations")), None)
    if annotations:
        sections.append(("Supplier category annotation audit", table(
            ("Source", "Group annotations linked to one leaf", "Groups read", "Agreement with provisional exact references"), [
                (name, item["counts"].get("one_valid_leaf_groups", 0), item["counts"].get("groups", 0),
                 f"{item['review_matches'].get('provisional_exact/exact', 0)} / "
                 f"{sum(count for key, count in item['review_matches'].items() if key.startswith('provisional_exact/'))}")
                for name, item in annotations.items()
            ]) + "<p>Agreement between supplier annotations and provisional references is measured separately from AgentTrained accuracy.</p>"))
    breadth = next((item for item in reversed(rounds) if item.get("panels")), None)
    if breadth:
        sections.append(("Exploratory classification breadth", breadth_evidence(breadth)))
    retrieval = next((item for item in reversed(rounds) if item.get("retrieval_metrics")), None)
    if retrieval:
        sections.append(("Catalog shortlist recall", retrieval_evidence(retrieval)))
    batch = next((item for item in reversed(rounds) if item.get("batch_performance")), None)
    if batch:
        sections.append(("LFM3 batch throughput", table(
            ("Batch size", "Measured", "Model calls", "Model records per second", "Identical outputs"), [
                (size, f"{values['measured']:,}/{values['target']:,}", values["model_calls"],
                 f"{speed:.2f}" if (speed := values.get("model_records_per_second")) else "—",
                 f"{values['same_outcome']:,}/{values['measured']:,}" if "same_outcome" in values else "Reference")
                for size, values in batch["batch_performance"].items()
            ])))
    bundle = next((item["standalone_bundle"] for item in reversed(rounds) if item.get("standalone_bundle")), None)
    if bundle:
        sections.append(("Standalone candidate", table(("Field", "Value"), list(bundle.items()))))
    challenger_bundle = next((item["challenger_bundle"] for item in reversed(rounds) if item.get("challenger_bundle")), None)
    if challenger_bundle:
        sections.append(("Compared sealed candidate", table(("Field", "Value"), list(challenger_bundle.items()))))
    replay = next((item["bundle_replay"] for item in reversed(rounds) if item.get("bundle_replay")), None)
    if replay:
        sections.append(("Sealed candidate replay", table(("Panel", "Measured", "Matching", "Direct resolver"), [
            (name, f"{row['measured']}/{row['target']}", row["matching"], row["direct"])
            for name, row in replay.items()
        ])))
    profile = {name: row for item in rounds for name, row in item.get("resolver_profile", {}).items()}
    if profile:
        sections.append(("DirtyInput route eligibility", table(
            ("Source", "Articles read", "Source inventory", "Standard evidence", "Guarded title", "Machine evidence", "Other routes", "Incomplete input"), [
                (name, f"{row['read']:,}/{row['target']:,}", f"{row.get('source_articles', row['target']):,}",
                 f"{row.get('standard_evidence', 0):,}", f"{row['direct_title']:,}",
                 f"{row['machine_evidence']:,}", f"{row['remaining']:,}", f"{row['errors']:,}")
                for name, row in profile.items()
            ]) + "<p>These counts show route eligibility. No model fallback was run and no full-file accuracy is inferred.</p>"))
    variant_profile = next((item["declared_variant_profile"] for item in reversed(rounds)
                            if item.get("declared_variant_profile")), None)
    if variant_profile:
        sections.append(("Declared variants in DirtyInput", table(
            ("Source", "Explicit variant fields", "Two named fields", "Unique role", "Eligible for lookup"), [
                (name, row.get("typed_variant_fields", 0), row.get("typed_variant_with_two_role_fields", 0),
                 row.get("typed_variant_with_unique_catalog_role", 0), row.get("declared_variant_matches", 0))
                for name, row in variant_profile.items()
            ])))
    native = next((item for item in reversed(rounds) if item.get("native_review")), None)
    if native:
        data = native["native_review"]
        before = native.get("metrics", {}).get("reference", {}).get("native_teacher", {})
        after = native.get("metrics", {}).get("challenger", {}).get("native_teacher", {})
        sections.append(("Native supplier review", table(("Measure", "Result"), [
            ("Source and measured articles", f"{data['source']} · {after.get('cases', 0)}/{data['records']}"),
            ("Full source article count", data.get("source_records", data["records"])),
            ("Cohort purpose", data.get("purpose", "provisional review").replace("_", " ").capitalize()),
            ("Teacher-assigned provisional level-4 labels", data["eligible"]),
            ("Unresolved references", data["records"] - data["eligible"]),
            ("Exact / labeled", paired_counts(before.get("labeled", {}), after.get("labeled", {}), "correct", "eligible")),
            ("Classified / measured", paired_counts(before, after, "classified", "cases")),
        ]) + "<p>Teacher judgments on real input are provisional. Unresolved cases are excluded from exact scoring.</p>"))
    readers = session.get("operational_verification", {}).get("full_supplier_ingestion", {})
    if readers:
        sections.append(("Packaged supplier readers", table(("File", "Articles", "Identifiers", "Parse seconds"), [
            (name, result["records"], result["identified"], result["seconds"])
            for name, result in readers.items()
        ])))
    if any(item.get("native_coverage") and item.get("teacher_review") for item in rounds):
        start = read_json(TASK / "experiments/sessions" / f"{session['session']}-start.json")
        coverage = standalone_coverage_table(reversed(rounds), start["input_fingerprints"])
        if coverage:
            sections.append(("Standalone DirtyInput outcome coverage", coverage))
    if "release_decision" in session:
        sections.append(("Release decision", table(("Field", "Outcome"), list(session["release_decision"].items()))))
    generated = next((item for item in reversed(rounds) if item.get("synthetic_inventory")), None)
    if generated:
        sections.append(("New synthetic variants", table(
            ("Split", "Examples", "Product groups", "Catalog branches", "Identities retained by parser"), [
                (split, row["records"], row["groups"], row["branches"], row["verified_parsing"])
                for split, row in generated["synthetic_inventory"].items()
            ]) + "<p>These counts describe generation and ingestion. The training section reports the audited inventory used for weight updates.</p>"))
    training = next((item for item in reversed(rounds) if item.get("training_progress")), None)
    if training:
        values = training["training_progress"]
        training_rows = [
            ("Run", training["round"]),
            ("Optimizer updates", f"{values['completed']} / {values['steps']}"),
            ("Registered training examples", values["records"]),
            ("Trainable parameters", f"{values['parameters']:,}"),
            ("First and latest observed losses", f"{values['first_loss']:.3f} → {values['last_loss']:.3f}"),
        ]
        if values.get("training_offset"):
            training_rows.append(("Updates before this segment", values["training_offset"]))
        if role := values.get("role_contrast"):
            training_rows.extend((
                ("Independent role groups used", role["observed_groups"]),
                ("Role-paired updates", values["targets"].get("role_pairs", 0)),
                ("Role review controls used", values["targets"].get("role_controls", 0)),
            ))
        if matched := values.get("matched_entailment"):
            training_rows.extend((
                ("Independent support groups used", matched["groups_seen"]),
                ("Matched support and rejection updates", values["targets"].get("matched_updates", 0)),
                ("Missing-evidence updates", values["targets"].get("review_updates", 0)),
            ))
        if scoped := values.get("query_scope"):
            training_rows.extend((
                ("Independent query groups used", scoped["groups_seen"]),
                ("Updates on distinctions between identically named classes", values["targets"].get("authored_scope", 0)),
                ("Updates on missing item or variant evidence", values["targets"].get("unidentified", 0)),
            ))
        sections.append(("Weight training", table(("Measure", "Result"), training_rows)
                        + "<p>These are training measurements. Classification quality is evaluated separately.</p>"))
    checkpoints = next((item for item in reversed(rounds) if item.get("checkpoint_scores")), None)
    if checkpoints:
        rows = []
        for name, variants in checkpoints["checkpoint_scores"].items():
            panel = checkpoints["panels"][name]
            for variant, scores in variants.items():
                rows.append((panel["label"], variant.replace("_", " "),
                             f"{panel['paired']} / {panel['target']}",
                             f"{scores.get('correct', 0)} / {scores.get('eligible', 0)}",
                             scores.get("wrong_eligible", 0),
                             f"{scores.get('appropriate_abstentions', 0)} / {scores.get('ambiguous', 0)}",
                             scores["semantic_inferences"], scores["reused_predictions"]))
        sections.append(("Matched training checkpoints", table(
            ("Panel", "Model", "Matched records", "Exact / eligible", "Wrong eligible labels",
             "Appropriate abstention", "New inferences", "Reused predictions"), rows,
        ) + "<p>Unresolved native records contribute to throughput but are excluded from correctness measures.</p>"))
    role_contrast = next((item["role_contrast_scores"] for item in reversed(rounds)
                          if item.get("role_contrast_scores")), None)
    if role_contrast:
        sections.append(("Product-role contrast", table(
            ("Model", "Groups", "Both roles preferred", "Both exactly selected", "Appropriate review", "New inferences", "Reused"),
            [(arm.replace("_", " "), scores.get("groups", 0), scores.get("both_roles_preferred", 0),
              scores.get("both_exact", 0), f"{scores.get('controls_reviewed', 0)} / {scores.get('controls', 0)}",
              scores.get("calls", 0), scores.get("replayed", 0)) for arm, scores in role_contrast.items()],
        ) + "<p>These Golden Synthetic development cases share an audited shortlist containing both labeled roles. "
            "This experiment measures semantic discrimination with those options supplied.</p>"))
    catalog_discovery = next((item for item in reversed(rounds) if item.get("catalog_label_retrieval")), None)
    if catalog_discovery:
        sections.append(("Official catalog option discovery", table(
            ("Model", "Articles", "Exact options from model", "Original shortlist", "With model suggestion", "Control suggestions"),
            [(arm.replace("_", " "), scores["records"], f"{scores['generated_exact']} / {scores['eligible']}",
              f"{scores['reference_at_8']} / {scores['eligible']}", f"{scores['merged_at_8']} / {scores['eligible']}",
              scores["control_suggestion"]) for arm, scores in catalog_discovery["catalog_label_retrieval"].items()],
        ) + "<p>These counts measure available catalog options before classification.</p>"))
    decision_gaps = next((item["decision_gaps"] for item in reversed(rounds) if item.get("decision_gaps")), None)
    if decision_gaps:
        sections.append(("Where eligible classifications diverged", table(
            ("Panel", "Recorded decision path", "Top 8", "Top 9–12", "Top 13–24", "Top 25–48", "Outside top 48"),
            [(panel, stage.replace("_", " "), *(depths.get(depth, 0) for depth in ("8", "12", "24", "48", "beyond_48")))
             for panel, paths in decision_gaps.items() for stage, depths in paths.items()],
        ) + "<p>Depth comes from the unchanged raw retrieval policy. The decision path comes from the recorded end-to-end output.</p>"))
    routes = next((item["decision_routes"] for item in reversed(rounds) if item.get("decision_routes")), None)
    if routes:
        sections.append(("Deterministic decision route audit", table(
            ("Panel", "Decision route", "Observed", "Exact / eligible", "Wrong labels", "True option in raw top eight on misses"),
            [(panel, name.replace("_", " "), counts["cases"], f"{counts['correct']} / {counts['eligible']}",
              counts["wrong_issued"], counts.get("miss_with_expected_in_raw_top8", "—"))
             for panel, items in routes.items() for name, counts in items.items()],
        ) + "<p>Outcome counts come from archived predictions. Route tracing uses no new semantic decisions.</p>"))
    support = next((item for item in reversed(rounds) if item.get("support_scores")), None)
    if support:
        rows = []
        for name, sides in support["support_scores"].items():
            panel = support["support_panels"][name]
            first, second = sides.get("reference", {}), sides.get("challenger", {})
            rows.append((panel["label"], f"{panel['observed_articles']} / {panel['available_cases']}",
                         paired_counts(first, second, "correct_supported", "supported_pairs"),
                         paired_counts(first, second, "correct_unsupported", "unsupported_pairs"),
                         paired_counts(first, second, "exact_preferred", "two_candidate_articles")))
        sections.append(("Candidate support comparison", table(
            ("Panel", "Articles evaluated", "Supported options accepted", "Unsupported options rejected",
             "Exact option scored above alternative"), rows,
        ) + "<p>The expected class is supplied as an option. These measurements isolate candidate scoring.</p>"))
    selective_checks = []
    for item in rounds:
        for cohort, arms in item.get("selective_support", {}).items():
            for arm, counts in arms.items():
                cells = [f"{counts.get(f'accepted_0_{kind}', 0)} / {counts.get(f'seen_{kind}', 0)}"
                         for kind in ("exact", "wrong")]
                reviewed = ("insufficient", "review")
                control_pass = sum(counts.get(f"accepted_0_{kind}", 0) for kind in reviewed)
                controls = sum(counts.get(f"seen_{kind}", 0) for kind in reviewed)
                unresolved = f"{counts.get('accepted_0_unresolved', 0)} / {counts.get('seen_unresolved', 0)}"
                selective_checks.append((item["round"], cohort.replace("_", " "), arm, *cells,
                                         f"{control_pass} / {controls}", unresolved))
    if selective_checks:
        sections.append(("Review of proposed categories", table(
            ("Run", "Scope", "Verifier", "Exact proposals accepted", "Wrong proposals accepted",
             "Missing-evidence proposals accepted", "Unresolved proposals accepted"), selective_checks,
        ) + "<p>These counts use a Yes–No score difference of zero. The score is uncalibrated. "
            "The denominator contains only previously proposed categories.</p>"))
    prefill = []
    for item in rounds:
        measured = item.get("binary_prefill", {})
        counts, times = measured.get("counts", {}), measured.get("median_seconds", {})
        if counts.get("scored_articles"):
            prefill.append((item["round"], counts["scored_articles"], counts["matched_proposals"],
                            f"{times['ordinary']:.3f} s", f"{times['cached']:.3f} s",
                            counts.get("changed_support_decisions", 0), counts.get("different_first_choice", 0),
                            counts.get("full_score_fallbacks", 0)))
    if prefill:
        sections.append(("Support scorer latency", table(
            ("Run", "Articles", "Candidate scores", "Full prompt median", "Shared prefix median",
             "Changed support decisions", "Changed top choices", "Full-score fallbacks"), prefill,
        ) + "<p>Both arms use the same adapter and candidate evidence. Timings cover scoring all eight candidates per article.</p>"))
    summary = session.get("summary", {})
    if summary:
        sections.extend((name, bullets([items] if isinstance(items, str) else items))
                        for name, items in summary.items() if items)
        sections.append(("Resources", table(("Measure", "Value"), [
            ("Elapsed session time", f"{session['elapsed_seconds'] / 60:.1f} minutes"),
            ("Measured run time", f"{session['experimental_seconds'] / 60:.1f} minutes"),
            ("Devices", ", ".join(sorted({item["device"] for item in rounds if item.get("device")}))),
            ("Peak worker RSS", f"{max((item.get('peak_process_rss_bytes', 0) for item in rounds), default=0) / 1024 ** 3:.2f} GiB"),
        ])))
    temporary = report.with_suffix(".html.tmp")
    render(temporary, "Teacher session · product classification", "Experimental results and progress.", sections)
    if session["status"] == "running" or (interactive and session["status"] == "awaiting_teacher_review"):
        temporary.write_text(temporary.read_text().replace("<title>", "<meta http-equiv='refresh' content='10'><title>", 1))
    temporary.replace(report)


def select_standalone(model_dir, release):
    from build_catalog_candidate import RELEASE as CATALOG_RELEASE, build as build_catalog
    from build_context_candidate import RELEASE as CONTEXT_RELEASE, build as build_context
    from build_evidence_candidate import RELEASE as EVIDENCE_RELEASE, build as build_evidence
    from build_supplier_candidate import RELEASE as SUPPLIER_RELEASE, build as build_supplier

    if release == SUPPLIER_RELEASE:
        directory = build_supplier()
        fixture = {"sku": "SYN-STANDALONE", "Name": "Spijkerbroek, jeansstof",
                   "Materiaal": "98% katoen, 2% elastaan"}
        expected = "7819/7830/8190/8205"
    elif release == CONTEXT_RELEASE:
        directory = build_context()
        fixture = {"sku": "SYN-STANDALONE", "Name": "Remvloeistof DOT 5.1",
                   "Description": "Reinig de omgeving eerst met remmenreiniger."}
        expected = "6952/7349/7367/7378"
    elif release == CATALOG_RELEASE:
        directory = build_catalog()
        fixture = {"sku": "SYN-STANDALONE", "Name": "Werkschoen met beschermneus hoog", "Veiligheidsklasse": "S7S"}
        expected = "7819/8370/8410/366349"
    elif release == EVIDENCE_RELEASE:
        directory = build_evidence()
        fixture = {"sku": "SYN-STANDALONE", "Name": "Hoge veiligheidsschoen", "Veiligheidsklasse": "S2"}
        expected = "7819/8370/8410/8417"
    else:
        raise ValueError(f"Unsupported standalone comparison bundle: {release}")
    manifest = verify(directory)
    runtime = directory / "runtime"
    package = spec_from_file_location("session_candidate_runtime", runtime / "__init__.py",
                                      submodule_search_locations=[str(runtime)])
    module = module_from_spec(package)
    sys.modules[package.name] = module
    package.loader.exec_module(module)
    classifier = import_module(f"{package.name}.classifier").Classifier(directory, model_dir)
    reader = import_module(f"{package.name}.supplier_input").iter_file_products
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=directory, check=True)
    payload = json.dumps([fixture])
    smoke = subprocess.run(
        [sys.executable, "-B", "classify.py", "--format", "json", "--description-language", "en"],
        cwd=directory, input=payload, text=True, capture_output=True, check=True,
    )
    result = json.loads(smoke.stdout)[0]
    entry = result["Classification"][0]
    if (result["ProductId"] != "SYN-STANDALONE" or result["ReleaseVersion"] != release
            or entry["Status"] != "classified"
            or entry["EzBaseClassification"] != classifier.catalog.result(expected, "en")):
        raise ValueError("Standalone CLI smoke changed the identifier, language or catalog path")
    return classifier, reader, {
        "release_id": manifest["release_id"], "path": directory.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(directory / "manifest.json"), "independent_cli_smoke": "passed",
        "portable_tests": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    index = spec["round"]
    folder = args.spec.parent
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    session = read_json(folder / "progress.json")
    current = {"round": index, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "updated_at": now()}
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"]) if spec.get("wall_deadline") else None
    checkpoint_buffer = timedelta(seconds=16)

    def can_start():
        return (monotonic() < args.deadline - 16
                and (wall_deadline is None or datetime.now(timezone.utc) < wall_deadline - checkpoint_buffer))
    cases = {method: defaultdict(list) for method in ("reference", "challenger")}
    breakdowns = {method: defaultdict(list) for method in cases}
    diagnostics_path = folder / f"diagnostics-{index:02}.jsonl"
    last = 0.0

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(), metrics={
            method: {
                "synthetic": quality(values["synthetic"]),
                "audit": compat(values["audit"]),
                "extra": {"cases": len(values["extra"]), **Counter(values["extra"])},
                "robustness": quality(values["robustness"]),
                "synthetic_breakdowns": {group: quality(rows) for group, rows in breakdowns[method].items()},
                "paired_synthetic_median_seconds": median(values["synthetic_latency"]) if values["synthetic_latency"] else None,
                "median_latency_seconds": median(values["latency"]) if values["latency"] else None,
                "semantic_inferences": sum(values["model_invocations"]),
                "native_teacher": {
                    "cases": len(values["native_statuses"]), **Counter(values["native_statuses"]),
                    "labeled": quality(values["native_labeled"]),
                },
            } for method, values in cases.items()
        })
        current["peak_process_rss_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write_json(folder / f"result-{index:02}.json", current)
        page(report, session, current)

    if not can_start():
        current.update(status="unmeasured", finished_at=now())
        publish("The interval ended before model setup", True)
        return
    publish("Loading the verified local model", True)
    standalone, file_reader = None, None
    standalone_arm = spec.get("standalone_arm", "challenger")
    if standalone_arm not in cases:
        raise ValueError(f"Unknown standalone comparison arm: {standalone_arm}")
    if spec.get("standalone_release"):
        standalone, file_reader, bundle_info = select_standalone(args.model_dir, spec["standalone_release"])
        current["standalone_bundle"] = bundle_info
        publish("Independent CLI and portable tests passed", True)
    engine = Classifier(BUNDLE, args.model_dir)
    engine.warm()
    current["device"] = engine.model.device
    adapter = None
    adapted_arm = spec.get("adapted_arm", "challenger")
    if descriptor := spec.get("adapter"):
        if standalone or adapted_arm not in cases:
            raise ValueError("Adapter evaluation requires a valid arm and the in-task comparison runtime")
        from adapter_trials import load_adapter

        adapter = load_adapter(ROOT, engine.model.model, descriptor)
        engine.model.model = adapter
        current["learned_adapter"] = {"arm": adapted_arm, **descriptor}
        publish("Loaded the checksum-verified experimental adapter", True)
    base, config, instructions = engine.search, engine.config.copy(), engine.instructions
    if standalone:
        if standalone.reference != engine.reference or standalone.catalog.version != engine.catalog.version:
            raise ValueError("Standalone comparison requires the same pinned model and catalog")
        standalone.search, standalone.model = base, engine.model

    def run_policy(method, product):
        started = monotonic()
        policy = spec[method]
        use_standalone = standalone is not None and method == standalone_arm
        compatible_footwear = (not use_standalone and policy.get("guard_footwear_host")
                               and footwear_host_in_title(product))
        explicit, anchor = None, None
        if not use_standalone and not product.reason:
            if policy.get("unicode_footwear_grades") and not compatible_footwear:
                explicit = unicode_footwear_candidate(engine.catalog, product)
                anchor = "footwear"
            if not explicit and policy.get("title_maintenance"):
                explicit = title_maintenance_candidate(
                    engine.catalog, product, specification_suffix=policy.get("maintenance_specification_suffix", False),
                )
                anchor = "maintenance"
            if not explicit and policy.get("maintenance_compounds"):
                explicit = compound_maintenance_candidate(engine.catalog, product)
                anchor = "maintenance"
            if not explicit and policy.get("garment_primary"):
                explicit = primary_garment_candidate(engine.catalog, product)
                anchor = "textile"
            if not explicit and policy.get("denim_identity"):
                explicit = denim_trouser_candidate(engine.catalog, product)
                anchor = "textile"
            if not explicit and policy.get("workwear_names"):
                explicit = workwear_name_candidate(engine.catalog, product)
                anchor = "textile"
            if not explicit and policy.get("fabric_qualifiers"):
                explicit = qualified_fabric_candidate(engine.catalog, product)
                anchor = "textile"
        if use_standalone:
            result, details = standalone.classify(product)
            status, leaf = predicted(result)
            entry = result["Classification"][0]
            if (result["ProductId"] != product.product_id or
                    result["ReleaseVersion"] != spec["standalone_release"]):
                raise ValueError("Standalone output changed the product or release identifier")
            if leaf and entry["EzBaseClassification"] != engine.catalog.result(leaf, entry["EzBaseClassification"]["DescriptionLanguage"]):
                raise ValueError("Standalone output disagrees with the pinned catalog")
        elif explicit:
            language = engine.catalog.language("nl-NL", explicit)
            result = engine.finish(product, "classified", detail=engine.catalog.result(explicit, language))
            status, leaf = predicted(result)
            details = {"candidates": [leaf], "margin": None, "model_seconds": None, "seconds": monotonic() - started,
                       f"{anchor}_anchor": leaf}
        else:
            status, leaf, details = classify(engine, base, config, instructions, product, policy)
        if leaf is not None and (leaf.count("/") != 3 or leaf not in engine.catalog.nodes):
            raise ValueError("Prediction falls outside the release catalog")
        if leaf and compatible_footwear and leaf.rsplit("/", 1)[0] in GEOMETRY:
            status, leaf = predicted(engine.finish(product, "needs_review", "compatible_product_only"))
            details["compatible_footwear"] = True
        cases[method]["latency"].append(details["seconds"])
        cases[method]["model_invocations"].append(details.get("model_seconds") is not None)
        return status, leaf, details

    def run(method, product):
        if adapter is not None and method != adapted_arm:
            with adapter.disable_adapter():
                return run_policy(method, product)
        return run_policy(method, product)

    def record_case(method, suite, key, status, leaf, info, **reference):
        with diagnostics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "method": method, "suite": suite, "key": key, "status": status, "prediction": leaf,
                "candidates": info["candidates"], "margin": info["margin"],
                "verification_margin": info.get("verification_margin"),
                "name_supported_candidates": info.get("name_supported_candidates"),
                "name_recovery": info.get("name_recovery"), "recheck_candidates": info.get("recheck_candidates"),
                "recheck_margin": info.get("recheck_margin"), "incidental_material": info.get("incidental_material"),
                "seconds": info["seconds"],
                "model_invoked": info.get("model_seconds") is not None,
                "expansion": info.get("expansion"),
                "footwear_anchor": info.get("footwear_anchor"),
                "compatible_footwear": info.get("compatible_footwear"),
                "textile_anchor": info.get("textile_anchor"),
                "maintenance_anchor": info.get("maintenance_anchor"),
                **reference,
            }, ensure_ascii=False) + "\n")

    synthetic = spec.get("synthetic", "confirmation" if index == 19 else "development" if index < 19 else None)
    audit_split = spec.get("audit", "holdout" if index == 20 else "development" if index != 19 else None)
    if synthetic:
        name = {
            "confirmation": "confirmation-v1.jsonl",
            "development": "v1.jsonl",
            "named": "named-v1.jsonl",
            "material": "material-v1.jsonl",
            "supplier-dev": "supplier-development-v2.jsonl",
            "supplier-confirmation": "supplier-confirmation-v2.jsonl",
            "sample-dev": "supplier-sample-v3-development.jsonl",
            "sample-confirmation": "supplier-sample-v3-confirmation.jsonl",
            "sample-package-check": "supplier-sample-v3-confirmation.jsonl",
            "sample-context-regression": "supplier-sample-v3-confirmation.jsonl",
            "sample-supplier-regression": "supplier-sample-v3-confirmation.jsonl",
            "supplier-maintenance-dev": "supplier-maintenance-development-v1.jsonl",
            "supplier-maintenance-confirmation": "supplier-maintenance-confirmation-v1.jsonl",
            "supplier-maintenance-replay": "supplier-maintenance-confirmation-v1.jsonl",
            "supplier-maintenance-specification-confirmation": "supplier-maintenance-specification-confirmation-v1.jsonl",
            "supplier-footwear-grade-confirmation": "supplier-footwear-grade-confirmation-v1.jsonl",
            "supplier-footwear-grade-replay": "supplier-footwear-grade-confirmation-v1.jsonl",
            "supplier-footwear-compatibility-confirmation": "supplier-footwear-compatibility-confirmation-v1.jsonl",
            "supplier-context-package-replay": "supplier-context-package-replay-v1.jsonl",
            "supplier-garment-boundary-dev": "supplier-garment-boundary-development-v1.jsonl",
            "supplier-maintenance-compound-dev": "supplier-maintenance-compound-development-v1.jsonl",
            "supplier-denim-dev": "supplier-denim-development-v1.jsonl",
            "supplier-workwear-names-dev": "supplier-workwear-names-development-v1.jsonl",
            "supplier-release-boundary-confirmation": "supplier-release-boundary-confirmation-v1.jsonl",
            "supplier-evidence-package-replay": "supplier-evidence-package-replay-v1.jsonl",
            "supplier-adapter-fallback-dev": "supplier-adapter-fallback-development-v1.jsonl",
            "supplier-fabric-qualifier-dev": "supplier-fabric-qualifier-development-v1.jsonl",
        }[synthetic]
        file = SYNTHETIC / name
        if spec.get("synthetic_sha256") and digest(file) != spec["synthetic_sha256"]:
            raise ValueError("Synthetic evaluation fingerprint changed")
        recorded = {}
        if spec.get("recorded_reference"):
            recorded = read_recorded_reference(TASK, spec["recorded_reference"], file, engine.catalog)
            current["recorded_reference"] = spec["recorded_reference"]
        rows = read_jsonl(file)
        filters = spec.get("synthetic_filters", {})
        if any(field not in {"segment", "group", "evidence_case", "source_profile"} for field in filters):
            raise ValueError("Unsupported synthetic filter")
        rows = [row for row in rows if all(row.get(key) in values for key, values in filters.items())]
        size, offset = spec.get("sample_size"), spec.get("sample_offset", 0)
        if offset < 0 or (offset and size is None):
            raise ValueError("A panel offset requires a non-negative index and a sample size")
        rows = select_synthetic_rows(rows, size + offset if size is not None else None, spec.get("sample_seed", 0))[offset:]
        if not rows:
            raise ValueError("No eligible records remain in the specified panel")
        current["synthetic_panel"] = {
            "records": len(rows), "offset": offset, "groups": len({row.get("group", row["id"]) for row in rows}),
            "sources": dict(Counter(row.get("source_profile", row.get("format", "json")) for row in rows)),
            "ids_sha256": hashlib.sha256("\n".join(row["id"] for row in rows).encode()).hexdigest(),
        }
        with TemporaryDirectory(dir=folder) as temporary:
            products = supplier_products(rows, Path(temporary)) if synthetic.startswith(("supplier-", "sample-")) else {
                row["id"]: next(safe_parse(json.dumps(row["input"]).encode(), "synthetic.json", ".json"))
                for row in rows
            }
            candidate_products = supplier_products(rows, Path(temporary), file_reader) if standalone else products
            if standalone and any(
                (product.evidence, product.language) !=
                (candidate_products[key].evidence, candidate_products[key].language)
                for key, product in products.items()
            ):
                raise ValueError("Standalone input normalization differs from evaluation normalization")
        for row in rows:
            if not can_start():
                break
            for method in cases:
                product = (candidate_products if standalone and method == standalone_arm else products)[row["id"]]
                archived = bool(recorded) and method == "reference"
                if archived:
                    previous = recorded[row["id"]]
                    if previous["expected"] != row["expected"] or previous["case_group"] != row.get("group", row["id"]):
                        raise ValueError("Recorded predictions refer to a different expected outcome or group")
                    status, leaf = previous["status"], previous["prediction"]
                    info = {"candidates": previous["candidates"], "margin": None, "seconds": None}
                else:
                    status, leaf, info = run(method, product)
                    cases[method]["synthetic_latency"].append(info["seconds"])
                measurement = row["expected"], leaf == row["expected"], status, leaf, info["candidates"]
                cases[method]["synthetic"].append(measurement)
                tags = {key: row[key] for key in ("format", "language", "segment", "evidence_case", "source_profile") if key in row}
                for axis, value in tags.items():
                    breakdowns[method][f"{axis}/{value}"].append(measurement)
                record_case(method, "synthetic", row["id"], status, leaf, info,
                            expected=row["expected"], case_group=row.get("group", row["id"]),
                            archived_reference=archived, **tags)
            publish(f"Paired synthetic evaluation · {len(cases['reference']['synthetic'])}/{len(rows)}")

    if spec.get("native_review"):
        review, native_products, standalone_products = read_native_review(
            TASK, spec["native_review"], engine.catalog, engine.manifest["catalog"]["sha256"], file_reader,
        )
        current["native_review"] = {
            "id": review["id"], "source": review["source_name"],
            "records": len(native_products), "eligible": review["eligible"],
            "source_records": review.get("source_records", len(native_products)),
            "purpose": spec["native_review"].get("purpose", "predeclared_provisional_review"),
            "reference_label": spec["native_review"].get("reference_label"),
            "candidate_label": spec["native_review"].get("candidate_label"),
        }
        for key, entry in review["records"].items():
            if not can_start():
                break
            for method in cases:
                product = standalone_products[key] if standalone and method == standalone_arm else native_products[key]
                status, leaf, info = run(method, product)
                cases[method]["native_statuses"].append(status)
                expected = entry["expected"]
                if expected:
                    cases[method]["native_labeled"].append((expected, leaf == expected, status, leaf, info["candidates"]))
                record_case(method, "native_teacher", key, status, leaf, info,
                            expected=expected, reference_status="teacher_labeled" if expected else "unresolved")
            publish(f"Native Teacher review · {len(cases['reference']['native_statuses'])}/{len(native_products)}")

    if synthetic == "confirmation" and not audit_split:
        distractions = (
            "Delivery: Steel storage cabinet for workshop pickup",
            "Packaging: Synthetic fabric bag with fastening cord",
            "Listing note: Replacement battery sold separately",
            "Shipping: Wood crate with removable side panels",
            "Documentation: Compatible box and wall support are listed elsewhere",
            "Beschikbaarheid: Meegeleverd transportrek van verzinkt staal",
        )
        development = read_jsonl(SYNTHETIC / "v1.jsonl")
        for distractor in distractions:
            for row in development:
                if not can_start():
                    break
                original = next(safe_parse(json.dumps(row["input"]).encode(), "synthetic.json", ".json"))
                product = replace(original, evidence=f"{original.evidence} | {distractor}")
                for method in cases:
                    status, leaf, info = run(method, product)
                    cases[method]["robustness"].append((row["expected"], leaf == row["expected"], status, leaf, info["candidates"]))
                publish("Measuring sensitivity to incidental listing text on development inputs")

    if audit_split:
        baseline = read_json(TASK / "experiments/evaluations/dirty-inputs-20261118.json")
        if digest(REPLAY) != baseline["runtime_artifact"]["sha256"]:
            raise ValueError("Supplier replay fingerprint changed")
        replay = {(row["result"]["Source"]["File"], str(row["sample_order"])): row for row in read_jsonl(REPLAY)}
        with (HOLDOUT if audit_split == "holdout" else DEV_AUDIT).open(encoding="utf-8") as stream:
            audit = list(csv.DictReader(stream, delimiter="\t"))
        with HOLDOUT.open(encoding="utf-8") as stream:
            hidden = {(row["file"], row["group_position"]) for row in csv.DictReader(stream, delimiter="\t")}
        keys = {(row["file"], row["group_position"]) for row in audit}
        if audit_split == "development" and keys & hidden:
            raise ValueError("Development and final supplier groups overlap")

        def product_of(row):
            result = row["result"]
            return Product(result["Source"]["File"], result["Source"]["Locator"], result["ProductId"],
                           result["SupplierId"], row["evidence"], result["InputLanguage"])

        for row in audit:
            if audit_split == "development" and row["iteration"] != "1":
                continue
            if not can_start():
                break
            source = replay[row["file"], row["group_position"]]
            for method in cases:
                status, leaf, info = run(method, product_of(source))
                compatible = [candidate for candidate in info["candidates"] if any(
                    re.search(row["accepted_leaf_pattern"], label, re.I)
                    for language, label in engine.catalog.nodes[candidate].items() if language in {"nl-NL", "en"})]
                matches = leaf in compatible
                cases[method]["audit"].append((status, leaf, matches, info["model_seconds"]))
                record_case(method, "supplier_type_audit", [row["file"], row["group_position"]],
                            status, leaf, info, type_compatible=matches, compatible_candidates=compatible)
            publish("Paired review of broad product types")

        extras = [
            (hashlib.sha256(f"{index}/{key}".encode()).hexdigest(), row) for key, row in replay.items()
            if key not in keys and key not in hidden and int(key[1]) not in {2, 6, 10, 14, 16}
        ]
        additional = sorted(extras, key=lambda item: item[0])
        for _, row in additional[:spec.get("audit_extras_limit")]:
            if not can_start():
                break
            status, _, _ = run("challenger", product_of(row))
            cases["challenger"]["extra"].append(status)
            cases["reference"]["extra"].append(predicted(row["result"])[0])
            publish("Additional supplier coverage against archived release outputs")
    panel = current.get("synthetic_panel")
    complete = panel is None or len(cases["reference"]["synthetic"]) == panel["records"]
    if current.get("native_review"):
        complete = complete and len(cases["reference"]["native_statuses"]) == current["native_review"]["records"]
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Measurements saved before the interval boundary", True)


if __name__ == "__main__":
    main()
