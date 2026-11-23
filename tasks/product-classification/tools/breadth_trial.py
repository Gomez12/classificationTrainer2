"""Compare the sealed semantic classifier with a two-slot fuzzy shortlist."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean, median
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from alternate_letter_options import AlternateLetterOptions
from article_kind_reserve import ArticleKindReserve
from catalog_alias_options import CatalogAliasOptions
from catalog_alias_search import ALIAS_SEARCH_MODES, CatalogAliasSearch
from component_scoped_search import ComponentScopedSearch
from corroborated_article_search import CorroboratedArticleSearch
from weighted_article_search import WEIGHTED_ARTICLE_MODES, WeightedArticleSearch
from mortise_lock_search import MORTISE_LOCK_FIRST, MORTISE_LOCK_MODE, MORTISE_LOCK_RATED, MortiseLockSearch
from declared_material_search import DeclaredMaterialSearch
from family_diversity_search import FamilyDiversitySearch
from archive_trial import reader
from adapter_trials import load_adapter, verified_adapter_directory
from article_context_options import ArticleContextOptions
from article_role_fusion import ARTICLE_ROLE_FUSION_MODE, ArticleRoleFusion
from article_field_retrieval import ARTICLE_FIELD_MODES
from article_series_policy import SEARCH_MODE, ArticleSeriesReview
from binary_options import BinaryOptions
from family_search import FamilySearch
from build_archive_candidate import ROOT, TASK, build
from catalog_language import CatalogLanguage, article_language_text
from conditional_choice_prior import ConditionalChoicePrior
from declared_variant import DeclaredVariant
from direct_title import DirectTitle
from explicit_compatibility_review import ExplicitCompatibilityReview
from explicit_review import ExplicitReview
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from field_agreement_reserve import FIELD_AGREEMENT_MODE
from golden_inputs import supplier_products
from label_coverage_search import LabelCoverageSearch
from legacy_article_options import LegacyArticleOptions, focused_article_evidence
from legacy_article_search import LegacyArticleSearch
from localized_workwear import LocalizedWorkwear
from locale_compact_options import LocaleCompactOptions
from localized_catalog_options import FullCatalogOptions, LocalizedCatalogOptions
from long_trial import page, select_synthetic_rows
from machine_evidence import MachineEvidence
from native_review import read_native_review, read_review_manifest
from numeric_options import NumericOptions
from option_evidence_terms import OptionEvidenceTerms
from permutation_options import PermutationOptions
from prefix_cache_options import PrefixCacheOptions
from role_expansion_search import (EXPANDED_WIDTH, REFERENCE_WIDTH, REVIEW_MODES, ROLE_AGREEMENT_MODE,
                                   ROLE_EXPANSION_MODE, ROLE_REPLACEMENT_MODE, ROLE_REVIEW_MODE, RoleExpansionSearch)
from role_retrieval import PROTECTED_COUNTS, ROLE_MODES
from review_shortlist import (AmbiguousReviewPair, ArticleKindReview, CorroboratedReviewPair, ExplicitVariantReview,
                              IndependentFieldChoice, OfferedCorroboratedRole, OfferedInterfaceChoice, OfferedMachineFunction,
                              OfferedMaterialChoice, ReviewShortlist)
from repeated_leaf_options import RepeatedLeafOptions, affects_candidates
from scoring_trace import ScoringTrace
from scoped_evidence_options import ScopedEvidenceOptions
from semantic_options import CompactOptions
from sibling_evidence_search import SIBLING_EVIDENCE_MODE, SiblingEvidenceSearch
from sold_configuration import SoldConfiguration
from sparse_part_review import SparsePartReview
from standard_conflict_evidence import StandardConflictEvidence
from standard_evidence import StandardEvidence
from structured_cutting_tool import StructuredCuttingTool
from structured_evidence_options import StructuredEvidenceOptions
from structured_standard import StructuredStandard
from structured_tool_drive import StructuredToolDrive
from tabular_metadata_options import TabularMetadataOptions, applies_to as uses_tabular_metadata
from title_retrieval import TITLE_MODES, search_view
from title_trial import predicted, quality
from typed_machine_tap import TypedMachineTap
from unresolved_supply_review import UnresolvedSupplyReview
from workwear_corroboration import ConfirmedWorkwear
from xml_context_options import XMLContextOptions


RESOLVER_TYPES = {"direct_title": DirectTitle, "machine_evidence": MachineEvidence,
                  "standard_evidence": StandardEvidence, "standard_conflict_evidence": StandardConflictEvidence,
                  "explicit_review": lambda _: ExplicitReview(), "localized_workwear": LocalizedWorkwear,
                  "article_series_review": lambda _: ArticleSeriesReview(),
                  "unresolved_supply_review": lambda _: UnresolvedSupplyReview(),
                  "sparse_part_review": SparsePartReview,
                  "compatibility_only_review": lambda _: ExplicitCompatibilityReview(),
                  "confirmed_workwear": ConfirmedWorkwear, "declared_variant": DeclaredVariant,
                  "sold_configuration": SoldConfiguration, "structured_standard": StructuredStandard,
                  "typed_machine_tap": TypedMachineTap, "structured_tool_drive": StructuredToolDrive,
                  "structured_cutting_tool": StructuredCuttingTool}


class FuzzyReserve:
    """Keep the leading lexical options and fill two tail slots from the fuzzy index."""

    def __init__(self, lexical, catalog):
        self.lexical = lexical
        self.catalog = catalog
        catalog.build_index(True)

    def retrieve(self, evidence, limit, language):
        baseline = self.lexical.retrieve(evidence, limit, language)
        if limit < 4 or len(baseline) != limit:
            return baseline
        used = {path for path, _ in baseline}
        alternatives = (path for path, _ in self.catalog.retrieve(evidence, limit * 3, fuzzy=True) if path not in used)
        return baseline[:-2] + [(next(alternatives, path), score) for path, score in baseline[-2:]]


def configured_arms(classifier, controls):
    search = classifier.search
    if not controls:
        return {
            "reference": (search, classifier.config, classifier.instructions, False, None),
            "challenger": (FuzzyReserve(search, classifier.catalog), classifier.config, classifier.instructions, False, None),
        }
    arms = {}
    resolvers = {
        key: function(classifier.catalog) for key, function in RESOLVER_TYPES.items()
        if any(item.get(key) for item in controls.values())
    }
    permitted = {"hybrid_limit", "minimum_retrieval_score", "minimum_model_margin", "fusion_lexical_weight",
                 "fusion_abstain_bias_cap", "fusion_abstain_bias_scale"}
    for name in ("reference", "challenger"):
        item = controls[name]
        overrides = item.get("overrides", {})
        if overrides.keys() - permitted:
            raise ValueError("Unrecognized experimental classifier settings")
        config = {**classifier.config, **overrides}
        if not 2 <= config["hybrid_limit"] <= 12:
            raise ValueError("Unsupported candidate count for LFM3 scoring")
        text = classifier.instructions
        if prompt := item.get("prompt"):
            source = (TASK / prompt["path"]).resolve()
            if not source.is_relative_to(TASK) or digest(source) != prompt["sha256"]:
                raise ValueError("Experimental prompt fingerprint changed")
            text = source.read_text(encoding="utf-8")
        mode = item.get("retrieval_mode", "baseline")
        if mode == SIBLING_EVIDENCE_MODE:
            if not classifier.article_series_review or item.get("family_search"):
                raise ValueError("Sibling reserve requires the original article-scoped search")
            candidate_search = SiblingEvidenceSearch(classifier.catalog, search)
        elif mode in REVIEW_MODES | {ROLE_EXPANSION_MODE, ROLE_REPLACEMENT_MODE}:
            width = REFERENCE_WIDTH if mode in REVIEW_MODES | {ROLE_REPLACEMENT_MODE} else EXPANDED_WIDTH
            if not classifier.article_series_review or config["hybrid_limit"] != width:
                raise ValueError("The independent role search requires the sealed scope and configured option width")
            candidate_search = RoleExpansionSearch(classifier.catalog, search, mode)
        elif mode == ARTICLE_ROLE_FUSION_MODE:
            if not classifier.article_series_review:
                raise ValueError("Article role fusion requires the original article-scoped runtime")
            candidate_search = ArticleRoleFusion(classifier.catalog, search)
        else:
            candidate_search = search if mode == "baseline" else search_view(classifier.catalog, search, mode)
        if item.get("family_search"):
            candidate_search = FamilySearch(classifier.catalog, candidate_search, classifier.model)
        selected = [(key, resolver) for key, resolver in resolvers.items() if item.get(key)]
        if len(selected) > 1:
            raise ValueError("An experimental arm may use one direct resolver")
        arms[name] = candidate_search, config, text, item.get("adapted", False), next(iter(selected), None)
    return arms


def predict(classifier, product, direct):
    started = monotonic()
    if direct and (leaf := direct[1].choose(product)):
        if direct[0] in {"standard_conflict_evidence", "explicit_review", "article_series_review", "unresolved_supply_review",
                         "sparse_part_review", "compatibility_only_review"}:
            reason = "ambiguous_product" if direct[0] == "standard_conflict_evidence" else leaf
            return classifier.finish(product, "needs_review", reason), {
                "candidates": [], "seconds": monotonic() - started, "model_seconds": None,
                "margin": None, "resolver": direct[0],
            }
        language = classifier.catalog.language("nl-NL", leaf)
        if language:
            detail = classifier.catalog.result(leaf, language)
            return classifier.finish(product, "classified", None, detail, "nl-NL"), {
                "candidates": [leaf], "seconds": monotonic() - started, "model_seconds": None,
                "margin": None, "resolver": direct[0],
            }
    search = classifier.search
    if isinstance(search, RoleExpansionSearch):
        original = classifier.series_search
        sealed = import_module(type(classifier).__module__)
        classifier.search = search.lexical
        classifier.series_search = search.attach(sealed.MachineFunctionSearch(classifier.catalog, search.lexical))
        try:
            result, info = classifier.classify(product)
        finally:
            classifier.search, classifier.series_search = search, original
    elif isinstance(search, (SiblingEvidenceSearch, LabelCoverageSearch, LegacyArticleSearch)):
        original = classifier.series_search
        deployed_search = search
        if isinstance(search, (ArticleKindReserve, CatalogAliasSearch, ComponentScopedSearch, CorroboratedArticleSearch,
                               DeclaredMaterialSearch, FamilyDiversitySearch, MortiseLockSearch, WeightedArticleSearch)):
            # Preserve the sealed classifier's native recovery type and evidence checks.
            sealed_classifier = import_module(type(classifier).__module__)
            deployed_search = sealed_classifier.MachineFunctionSearch(classifier.catalog, search.baseline.lexical)
            deployed_search.retrieve_product = search.retrieve_product
        classifier.search, classifier.series_search = search.baseline.lexical, deployed_search
        try:
            if isinstance(search, SiblingEvidenceSearch):
                search.applied = False
            result, info = classifier.classify(product)
            if isinstance(search, SiblingEvidenceSearch):
                info["sibling_evidence_reserve"] = search.applied
        finally:
            classifier.search, classifier.series_search = search, original
    else:
        result, info = classifier.classify(product)
    if info.get("localized_workwear_anchor"):
        info["resolver"] = "localized_workwear"
    elif info.get("standard_anchor"):
        info["resolver"] = "standard_evidence"
    return result, info


def predict_with_review_recovery(classifier, product, direct, binary, base):
    classifier.model = base
    result, original = predict(classifier, product, direct)
    if predicted(result)[0] != "needs_review":
        return result, original
    config = classifier.config
    classifier.model = binary
    classifier.config = {**config, "fusion_abstain_bias_cap": 0, "fusion_abstain_bias_scale": 0}
    try:
        candidate, retrieved = predict(classifier, product, direct)
    finally:
        classifier.model, classifier.config = base, config
    selected = predicted(candidate)[0] == "classified"
    model_times = [entry["model_seconds"] for entry in (original, retrieved) if entry["model_seconds"] is not None]
    return (candidate if selected else result), {
        **(retrieved if selected else original),
        "seconds": original["seconds"] + retrieved["seconds"],
        "model_seconds": sum(model_times) if model_times else None,
        "binary_scores": binary.last if retrieved["model_seconds"] is not None else None,
        "review_recovered": selected,
    }


def sealed_challenger(spec, bundle, reference, model_dir):
    name = spec.get("challenger_bundle")
    if not name:
        return None, None
    if spec.get("adapter") or spec.get("recorded_reference"):
        raise ValueError("A sealed package comparison needs fresh, unadapted inference")
    candidate = bundle.parent / identifier(name)
    manifest = verify(candidate)
    candidate_hash = digest(candidate / "manifest.json")
    expected_hash = spec.get("challenger", {}).get("manifest_sha256")
    if expected_hash and candidate_hash != expected_hash:
        raise ValueError("The sealed challenger differs from its reviewed manifest")
    shared = (
        "resources/policy.json", "model/reference.json", "runtime/retrieval.py", "runtime/semantic.py",
        "runtime/catalog.py", "runtime/archives.py", "schemas/product-result.schema.json", "instructions/classify.md",
        "runtime/ingest.py", "runtime/supplier_input.py", "runtime/supplier_adapters.py",
        "runtime/supplier_archive.py", "runtime/legacy_supplier.py", "runtime/tabular_supplier.py",
    )
    retrieval_source = "runtime/retrieval.py"
    retrieval_change = spec.get("retrieval_implementation")
    if retrieval_change:
        base_files = {path: item["sha256"] for path, item in reference.manifest["artifacts"].items()}
        test_files = {path: item["sha256"] for path, item in manifest["artifacts"].items()}
        differences = {path for path in base_files.keys() | test_files.keys()
                       if base_files.get(path) != test_files.get(path)}
        if (differences != {retrieval_source}
                or retrieval_change != {"reference_sha256": base_files.get(retrieval_source),
                                        "challenger_sha256": test_files.get(retrieval_source)}):
            raise ValueError("Expected exactly the registered retrieval source change")
        shared = tuple(path for path in shared if path != retrieval_source)
    if spec.get("verify_confirmed_legacy_package") or spec.get("verify_certified_hardware_package"):
        original = reference.manifest["artifacts"]
        revised = manifest["artifacts"]
        changes = {path for path in original.keys() | revised.keys()
                   if original.get(path, {}).get("sha256") != revised.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/legacy_field_roles.py", "runtime/legacy_article_search.py",
                    "runtime/legacy_article_options.py", "tests/test_confirmed_legacy_scope.py"}
        if spec.get("verify_certified_hardware_package"):
            expected = {"runtime/classifier.py", "runtime/certified_hardware.py", "tests/test_certified_hardware.py"}
            scope = spec["verify_certified_hardware_package"]
            if scope in {"claim_scope", "local_claim_scope", "operator_scope", "operator_fields", "bearing_scope"}:
                expected.update({"runtime/hardware_claim_scope.py", "tests/test_hardware_claim_scope.py"})
            if scope in {"local_claim_scope", "operator_scope", "operator_fields", "bearing_scope"}:
                expected.update({"runtime/hardware_claim_context.py", "tests/test_hardware_claim_context.py"})
            if scope in {"operator_scope", "operator_fields", "bearing_scope"}:
                expected.update({"runtime/hardware_operator_choice.py", "tests/test_hardware_operator_choice.py"})
            if scope in {"operator_fields", "bearing_scope"}:
                expected.update({"runtime/hardware_operator_fields.py", "tests/test_hardware_operator_fields.py"})
            if scope == "bearing_scope":
                expected.add("tests/test_hardware_bearing_scope.py")
        if changes != expected:
            raise ValueError("The sealed package changed something outside its declared scope")
    if spec.get("verify_prefix_cache_package"):
        original = reference.manifest["artifacts"]
        revised = manifest["artifacts"]
        changes = {path for path in original.keys() | revised.keys()
                   if original.get(path, {}).get("sha256") != revised.get(path, {}).get("sha256")}
        if changes != {"runtime/classifier.py", "runtime/prefix_cache_options.py", "tests/test_prefix_cache.py"}:
            raise ValueError("The fixed-prefix package changed unrelated artifacts")
    if spec.get("verify_explicit_compatibility_package"):
        before, after = reference.manifest["artifacts"], manifest["artifacts"]
        changes = {path for path in before.keys() | after.keys()
                   if before.get(path, {}).get("sha256") != after.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/explicit_compatibility_review.py",
                    "tests/test_explicit_compatibility_review.py"}
        if changes != expected:
            raise ValueError("The explicit compatibility package changed unrelated artifacts")
    if spec.get("verify_tool_function_package"):
        before, after = reference.manifest["artifacts"], manifest["artifacts"]
        changes = {path for path in before.keys() | after.keys()
                   if before.get(path, {}).get("sha256") != after.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/machine_function_search.py",
                    "runtime/machine_article_fields.py", "tests/test_machine_function_scope.py"}
        if changes != expected or manifest["base_manifest_sha256"] != digest(bundle / "manifest.json"):
            raise ValueError("The powered tool package changed something beyond the reviewed scope")
    if spec.get("verify_article_kind_package"):
        before, after = reference.manifest["artifacts"], manifest["artifacts"]
        changes = {path for path in before.keys() | after.keys()
                   if before.get(path, {}).get("sha256") != after.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/article_kind_reserve.py", "runtime/article_kind_retry.py",
                    "tests/test_article_kind_retry.py"}
        if changes != expected or manifest["base_manifest_sha256"] != digest(bundle / "manifest.json"):
            raise ValueError("The article-kind package contains unrelated changes")
    if spec.get("verify_article_interface_package"):
        before, after = reference.manifest["artifacts"], manifest["artifacts"]
        changes = {path for path in before.keys() | after.keys()
                   if before.get(path, {}).get("sha256") != after.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/catalog_qualifier_guard.py",
                    "runtime/declared_interface_guard.py", "tests/test_declared_interface.py"}
        if changes != expected or manifest["base_manifest_sha256"] != digest(bundle / "manifest.json"):
            raise ValueError("The declared-interface package contains unrelated changes")
    if spec.get("verify_rated_mortise_package"):
        before, after = reference.manifest["artifacts"], manifest["artifacts"]
        changes = {path for path in before.keys() | after.keys()
                   if before.get(path, {}).get("sha256") != after.get(path, {}).get("sha256")}
        expected = {"runtime/classifier.py", "runtime/mortise_lock_search.py", "tests/test_rated_mortise.py"}
        if changes != expected or manifest["base_manifest_sha256"] != digest(bundle / "manifest.json"):
            raise ValueError("The rated mortise package contains unrelated changes")
    if (manifest["catalog"] != reference.manifest["catalog"] or manifest["models"] != reference.manifest["models"]
            or any(digest(candidate / path) != digest(bundle / path) for path in shared)):
        raise ValueError("The compared releases differ in parsing, catalogue, policy or model")
    reader(candidate, "breadth_challenger_runtime")
    runtime = import_module("breadth_challenger_runtime.classifier")
    engine = runtime.Classifier(candidate, model_dir)
    engine.model = reference.model
    engine.search = runtime.ProductSearch(engine.catalog) if retrieval_change else reference.search
    return engine, {
        "release_id": manifest["release_id"], "path": candidate.relative_to(ROOT).as_posix(),
        "manifest_sha256": candidate_hash,
    }


def recorded_predictions(spec, bundle_sha256, device):
    descriptor = spec.get("recorded_reference")
    if not descriptor:
        return {}
    run = descriptor["round"]
    arm = descriptor.get("arm", "reference")
    session = identifier(descriptor.get("session", spec["session"]))
    if (arm not in {"reference", "challenger"} or type(run) is not int or run < 1
            or (session == spec["session"] and run >= spec["round"])):
        raise ValueError("Invalid recorded comparison arm")
    archive = read_json(TASK / "experiments/evaluations" / f"{session}.json")
    if session != spec["session"] and archive.get("status") != "completed":
        raise ValueError("Cross-session references require a completed Teacher session")
    prior = next(item for item in archive["rounds"] if item["round"] == run)
    config = read_json(TASK / "experiments/configs" / f"{session}-{run:02}.json")
    measured_bundle = (prior.get("challenger_bundle") if arm == "challenger" else None) or prior["standalone_bundle"]
    if (prior["status"] not in {"measured", "partial"} or not prior.get("teacher_review") or prior["device"] != device
            or measured_bundle["manifest_sha256"] != bundle_sha256
            or config["catalog_version"] != spec["catalog_version"]
            or config["models"] != spec["models"] or config["sample_seed"] != spec["sample_seed"]
            or config.get("python_hash_seed") != spec.get("python_hash_seed")
            or config.get("adapter") != spec.get("adapter")
            or config["arm_policies"][arm] != spec["arm_policies"]["reference"]):
        raise ValueError("The recorded arm differs from the current reference configuration")
    required = {"tools/catalog_retrieval.py", "tools/golden_inputs.py"}
    policy = spec["arm_policies"]["reference"]
    if policy.get("retrieval_mode") == SIBLING_EVIDENCE_MODE:
        required.update(("tools/breadth_trial.py", "tools/sibling_evidence_search.py", "tools/xml_context_search.py",
                         "tools/role_retrieval.py"))
    if policy.get("retrieval_mode") in ALIAS_SEARCH_MODES:
        required.update(("tools/catalog_alias_search.py", "tools/machine_function_search.py", "tools/product_names.py",
                         "tools/role_retrieval.py", "experiments/candidates/catalog-aliases/multilingual-role-aliases-v1.tsv"))
    if policy.get("retrieval_mode") in WEIGHTED_ARTICLE_MODES:
        required.update(("tools/weighted_article_search.py", "tools/article_field_retrieval.py",
                         "tools/machine_function_search.py", "tools/product_names.py"))
    if policy.get("retrieval_mode") in {MORTISE_LOCK_MODE, MORTISE_LOCK_FIRST, MORTISE_LOCK_RATED}:
        required.update(("tools/mortise_lock_search.py", "tools/machine_function_search.py",
                         "tools/certified_hardware.py", "tools/product_names.py"))
    if policy.get("retrieval_mode") == "weighted_included_components":
        required.update(("tools/component_scoped_search.py", "tools/weighted_article_search.py",
                         "tools/article_field_retrieval.py", "tools/machine_function_search.py", "tools/product_names.py"))
    if policy.get("retrieval_mode") in ARTICLE_FIELD_MODES:
        required.update(("tools/article_field_retrieval.py", "tools/title_retrieval.py", "tools/product_names.py"))
    if policy.get("retrieval_mode") == SEARCH_MODE or policy.get("article_series_review"):
        required.update(("tools/article_field_retrieval.py", "tools/article_series_policy.py", "tools/title_retrieval.py",
                         "tools/explicit_review.py", "tools/product_names.py", "tools/breadth_trial.py"))
    if policy.get("retrieval_mode") in TITLE_MODES:
        required.add("tools/title_retrieval.py")
    if policy.get("retrieval_mode") in ROLE_MODES | PROTECTED_COUNTS.keys():
        required.update(("tools/title_retrieval.py", "tools/role_retrieval.py", "tools/product_names.py"))
    if policy.get("direct_title"):
        required.update(("tools/direct_title.py", "tools/breadth_trial.py"))
    if policy.get("retrieval_mode") == "cross_field_catalog":
        required.update(("tools/cross_field_catalog.py", "tools/title_retrieval.py",
                         "tools/product_names.py", "tools/role_retrieval.py",
                         "tools/standard_evidence.py", "tools/technical_retrieval.py"))
    if policy.get("retrieval_mode") in {"powered_catalog", "powered_catalog_aliases"}:
        required.update(("tools/powered_catalog.py", "tools/title_retrieval.py", "tools/machine_evidence.py",
                         "tools/product_names.py", "tools/role_retrieval.py"))
    if policy.get("machine_evidence"):
        required.update(("tools/machine_evidence.py", "tools/breadth_trial.py"))
    if policy.get("standard_evidence"):
        required.update(("tools/standard_evidence.py", "tools/technical_retrieval.py", "tools/breadth_trial.py"))
    if policy.get("structured_standard"):
        required.update(("tools/structured_standard.py", "tools/standard_evidence.py", "tools/technical_retrieval.py",
                         "tools/typed_standard_gate.py", "tools/explicit_review.py", "tools/breadth_trial.py"))
    if policy.get("typed_machine_tap"):
        required.update(("tools/typed_machine_tap.py", "tools/explicit_review.py", "tools/product_names.py",
                         "tools/breadth_trial.py"))
    if policy.get("structured_tool_drive"):
        required.update(("tools/structured_tool_drive.py", "tools/explicit_review.py", "tools/product_names.py",
                         "tools/breadth_trial.py"))
    if policy.get("structured_cutting_tool"):
        required.update(("tools/structured_cutting_tool.py", "tools/explicit_review.py", "tools/product_names.py",
                         "tools/typed_standard_gate.py", "tools/technical_retrieval.py", "tools/breadth_trial.py"))
    if policy.get("standard_conflict_evidence"):
        required.update(("tools/standard_evidence.py", "tools/standard_conflict_evidence.py",
                         "tools/technical_retrieval.py", "tools/breadth_trial.py"))
    if policy.get("scoped_evidence_options"):
        required.update(("tools/scoped_evidence_options.py", "tools/product_names.py", "tools/breadth_trial.py"))
    if policy.get("article_context_options"):
        required.update(("tools/article_context_options.py", "tools/article_field_retrieval.py",
                         "tools/catalog_retrieval.py", "tools/breadth_trial.py"))
    if policy.get("numeric_options"):
        required.update(("tools/numeric_options.py", "tools/binary_options.py", "tools/breadth_trial.py"))
    if policy.get("unresolved_supply_review"):
        required.update(("tools/unresolved_supply_review.py", "tools/article_field_retrieval.py",
                         "tools/product_names.py", "tools/explicit_review.py", "tools/breadth_trial.py"))
    if policy.get("xml_context_options"):
        required.update(("tools/xml_context_options.py", "tools/xml_context_evidence.py",
                         "tools/product_names.py", "tools/breadth_trial.py"))
    if policy.get("compact_options"):
        required.update(("tools/semantic_options.py", "tools/breadth_trial.py"))
    if policy.get("permutation_options"):
        required.update(("tools/permutation_options.py", "tools/breadth_trial.py"))
    if "binary_review_score" in policy:
        required.update(("tools/binary_options.py", "tools/breadth_trial.py"))
    if policy.get("source_language_options"):
        required.update(("tools/scoring_trace.py", "tools/breadth_trial.py"))
    if policy.get("localized_catalog_options"):
        required.update(("tools/localized_catalog_options.py", "tools/breadth_trial.py"))
    if policy.get("structured_evidence_options"):
        required.update(("tools/structured_evidence_options.py", "tools/breadth_trial.py"))
    if policy.get("repeated_leaf_options"):
        required.update(("tools/repeated_leaf_options.py", "tools/localized_catalog_options.py", "tools/breadth_trial.py"))
    if "option_evidence_terms" in policy:
        required.update(("tools/option_evidence_terms.py", "tools/localized_catalog_options.py",
                         "tools/role_retrieval.py", "tools/breadth_trial.py"))
    if policy.get("trace_scores"):
        required.add("tools/scoring_trace.py")
    if policy.get("family_search"):
        required.update(("tools/family_search.py", "tools/breadth_trial.py"))
    if policy.get("explicit_review"):
        required.update(("tools/explicit_review.py", "tools/breadth_trial.py", "tools/product_names.py"))
    if policy.get("localized_workwear"):
        required.update(("tools/localized_workwear.py", "tools/textile_search.py", "tools/breadth_trial.py"))
    if policy.get("declared_variant") or policy.get("sold_configuration"):
        required.update(("tools/declared_variant.py", "tools/explicit_review.py", "tools/product_names.py",
                         "tools/role_retrieval.py", "tools/standard_evidence.py", "tools/breadth_trial.py"))
    if policy.get("sold_configuration"):
        required.add("tools/sold_configuration.py")
    if policy.get("confirmed_workwear"):
        required.update(("tools/workwear_corroboration.py", "tools/localized_workwear.py",
                         "tools/explicit_review.py", "tools/textile_search.py", "tools/breadth_trial.py"))
    if any(panel.get("native_review") and panel == config["panels"].get(name)
           for name, panel in spec["panels"].items()):
        required.add("tools/native_review.py")
    for name in required:
        if config["implementations"][name] != spec["implementations"][name]:
            raise ValueError("The reference retrieval or normalization code changed")
    source = prior["diagnostics"]
    path = (ROOT / source["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != source["sha256"]:
        raise ValueError("The recorded predictions differ from their checksum")
    matched = {name for name, panel in spec["panels"].items() if panel == config["panels"].get(name)
               and prior["panels"].get(name, {}).get("paired") == panel["count"]}
    predictions = defaultdict(dict)
    for row in read_jsonl(path):
        if row["method"] == arm and row["suite"] in matched:
            values = predictions[row["suite"]]
            if row["id"] in values:
                raise ValueError("Duplicate recorded outcome")
            values[row["id"]] = row
    if any(len(predictions[name]) != spec["panels"][name]["count"] for name in matched):
        raise ValueError("Incomplete recorded panel")
    return predictions


def select_record_ids(rows, panel):
    identifiers = panel["record_ids"]
    by_id = {row["id"]: row for row in rows}
    if (not isinstance(identifiers, list) or len(identifiers) != panel["count"]
            or any(not isinstance(identity, str) for identity in identifiers)
            or len(set(identifiers)) != len(identifiers)
            or len(by_id) != len(rows) or not set(identifiers) <= by_id.keys()):
        raise ValueError("Panel records must name distinct cases in the same registered dataset")
    return [by_id[identity] for identity in identifiers]


def native_panel_rows(panel, review):
    rows = [{"id": name, "expected": row["expected"],
             "group": row.get("evaluation_group", row["group_sha256"]),
             "segment": review["source_name"], "validation_status": row["validation_status"],
             "family_seen_in_prior_data": row.get("family_seen_in_prior_data")}
            for name, row in review["records"].items()]
    if "record_ids" in panel:
        selected = select_record_ids(rows, panel)
        groups = {row["group"] for row in selected}
        if {row["id"] for row in rows if row["group"] in groups} != set(panel["record_ids"]):
            raise ValueError("A native panel subset must preserve complete evaluation groups")
        rows = selected
    if len(rows) != panel["count"]:
        raise ValueError("The native evaluation panel does not match its predeclared count")
    return rows


def validate_native_panels(panels):
    for panel in panels.values():
        if descriptor := panel.get("native_review"):
            native_panel_rows(panel, read_review_manifest(TASK, descriptor))


def load_panel(panel, seed, parse_file, classifier, manifest, folder):
    if descriptor := panel.get("native_review"):
        review, products, _ = read_native_review(TASK, descriptor, classifier.catalog,
                                                manifest["catalog"]["sha256"], parse_file)
        return native_panel_rows(panel, review), products
    dataset = TASK / "datasets/checkdata/goldensynthetic" / panel["file"]
    if digest(dataset) != panel["sha256"]:
        raise ValueError("The predeclared dataset differs from its fingerprint")
    authored = read_jsonl(dataset)
    if "record_ids" in panel:
        rows = select_record_ids(authored, panel)
    else:
        rows = select_synthetic_rows(authored, panel["count"], seed)
    with TemporaryDirectory(dir=folder) as fixtures:
        products = supplier_products(rows, Path(fixtures), parse_file)
    return rows, products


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
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "panels": {}}
    measurements = defaultdict(lambda: defaultdict(list))
    latencies = defaultdict(list)
    calls = Counter()
    resolutions = defaultdict(lambda: defaultdict(Counter))
    staged = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    breakdowns = defaultdict(lambda: defaultdict(list))
    last = 0.0

    def available():
        return (monotonic() < args.deadline - 18
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=18))

    def group_rate(method, panel):
        measured = groups[method][panel].values()
        return fmean(fmean(values) for values in measured) if measured else None

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(), panel_scores={
            name: {method: {**quality(values[name]), "group_weighted_exact": group_rate(method, name)}
                   for method, values in measurements.items()}
            for name in spec["panels"]
        }, metrics={
            method: {
                "synthetic": quality(measurements[method]["breadth"]),
                "guard": quality(measurements[method]["guard"]),
                "synthetic_breakdowns": {name: quality(rows) for name, rows in breakdowns[method].items()},
                "group_weighted_exact": group_rate(method, "breadth"),
                "median_latency_seconds": median(latencies[method]) if latencies[method] else None,
                "semantic_inferences": calls[method],
            } for method in ("reference", "challenger")
        })
        current.update({f"{kind}_resolutions": values for kind, values in resolutions.items()})
        if staged:
            current["review_rescue"] = staged
        current["peak_process_rss_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Checking native evaluation group selections", True)
    validate_native_panels(spec["panels"])
    publish("Loading the verified model and the two retrieval policies", True)
    bundle = (ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
              if spec.get("bundle") else build())
    manifest = verify(bundle)
    parse_file = reader(bundle, "breadth_trial_runtime")
    classifier_type = import_module("breadth_trial_runtime.classifier").Classifier
    classifier = classifier_type(bundle, args.model_dir)
    classifier.warm()
    adapter = spec.get("adapter")
    if adapter:
        classifier.model.model = load_adapter(ROOT, classifier.model.model, adapter)
        # The standalone MPS prefix cache must never span different active weights.
        classifier.adapter = verified_adapter_directory(ROOT, adapter)
        current.update(learned_adapter=adapter, shared_prefix_cache=False)
    base_model = classifier.model
    model_views = {
        name: CompactOptions(base_model, arm.get("explicit_abstention", False))
        for name, arm in spec.get("arm_policies", {}).items() if arm.get("compact_options")
    }
    for name, arm in spec.get("arm_policies", {}).items():
        if arm.get("prefix_cache"):
            if name in model_views or adapter:
                raise ValueError("The prefix-cache comparison requires the unchanged base-model prompt")
            model_views[name] = PrefixCacheOptions(base_model)
        if arm.get("scoped_evidence_options"):
            if name in model_views:
                raise ValueError("Grouped evidence requires the original shortlist presentation")
            model_views[name] = ScopedEvidenceOptions(base_model)
        if "catalog_alias_hints" in arm:
            if name in model_views or type(arm["catalog_alias_hints"]) is not bool:
                raise ValueError("Catalog alias hints require the original representation and a Boolean control")
            model_views[name] = CatalogAliasOptions(base_model, arm["catalog_alias_hints"])
        if arm.get("article_context_options"):
            if name in model_views:
                raise ValueError("Article context filtering requires the original shortlist presentation")
            model_views[name] = ArticleContextOptions(base_model)
        if arm.get("numeric_options"):
            if name in model_views:
                raise ValueError("Numeric identifiers require the original shortlist presentation")
            model_views[name] = NumericOptions(base_model)
        if arm.get("xml_context_options"):
            if name in model_views:
                raise ValueError("XML context filtering requires the original shortlist presentation")
            model_views[name] = XMLContextOptions(base_model)
        if legacy_options := arm.get("legacy_article_options"):
            expected_mode = ("legacy_article_confirmed" if legacy_options == "confirmed_article" else "legacy_article_normalized")
            if (name in model_views or arm.get("retrieval_mode") != expected_mode
                    or legacy_options not in (True, "confirmed_alias", "confirmed_article")):
                raise ValueError("Focused legacy evidence requires the same normalized shortlist")
            model_views[name] = LegacyArticleOptions(base_model, "all" if legacy_options is True else legacy_options)
        if arm.get("locale_compact_options"):
            if name in model_views:
                raise ValueError("Compact localized options require one presentation policy")
            model_views[name] = LocaleCompactOptions(base_model, include_abstention=(
                arm["locale_compact_options"] != "implicit_review"
            ))
        if arm.get("localized_catalog_options"):
            if name in model_views:
                raise ValueError("Localized catalog paths require the original shortlist presentation")
            view = FullCatalogOptions if arm["localized_catalog_options"] == "full" else LocalizedCatalogOptions
            model_views[name] = view(base_model)
        if arm.get("structured_evidence_options"):
            if name in model_views:
                raise ValueError("Structured evidence requires the original candidates")
            model_views[name] = StructuredEvidenceOptions(base_model)
        if arm.get("repeated_leaf_options"):
            if name in model_views:
                raise ValueError("Repeated-leaf context requires the original candidate presentation")
            model_views[name] = RepeatedLeafOptions(base_model)
        if "option_evidence_terms" in arm:
            if name in model_views or type(arm["option_evidence_terms"]) is not bool:
                raise ValueError("Option evidence requires original labels and a Boolean control")
            model_views[name] = OptionEvidenceTerms(base_model, arm["option_evidence_terms"])
        if arm.get("alternate_letter_options"):
            if (name in model_views or arm.get("permutation_options")
                    or arm.get("retrieval_mode") != ROLE_EXPANSION_MODE):
                raise ValueError("The alternate answer code requires the unchanged expanded shortlist")
            model_views[name] = AlternateLetterOptions(base_model)
        if arm.get("permutation_options"):
            if name in model_views:
                raise ValueError("Option permutation and compaction are separate probes")
            model_views[name] = PermutationOptions(base_model)
        if "conditional_choice_prior" in arm:
            if name in model_views or name != "challenger" or spec.get("challenger_bundle"):
                raise ValueError("Conditional choice scoring requires the original standalone comparison")
            model_views[name] = ConditionalChoicePrior(base_model, arm["conditional_choice_prior"])
        if arm.get("tabular_metadata_options"):
            if name in model_views or name != "challenger" or spec.get("challenger_bundle"):
                raise ValueError("Tabular metadata comparison requires original standalone options")
            model_views[name] = TabularMetadataOptions(base_model)
        if "binary_review_score" in arm:
            if name in model_views:
                raise ValueError("Binary scoring requires the original option data")
            model_views[name] = BinaryOptions(base_model, arm["binary_review_score"])
    current["device"] = base_model.device
    current["standalone_bundle"] = {
        "release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(bundle / "manifest.json"),
    }
    methods = configured_arms(classifier, spec.get("arm_policies"))
    recovery_arms = {name for name, config in spec.get("arm_policies", {}).items() if config.get("binary_review_recovery")}
    if any(not isinstance(model_views.get(name), BinaryOptions) or spec["arm_policies"][name].get("overrides")
           for name in recovery_arms):
        raise ValueError("Review recovery requires a binary model view and the original decision policy")
    for name, arm in spec.get("arm_policies", {}).items():
        if arm.get("trace_scores") or arm.get("source_language_options"):
            if name in model_views or spec.get("challenger_bundle"):
                raise ValueError("Traced inference requires the original LFM3 option scores and one verified bundle")
            search, *policy = methods[name]
            catalog = classifier.catalog if arm.get("source_language_options") else None
            trace = ScoringTrace(search, base_model, catalog)
            methods[name] = (trace, *policy)
            model_views[name] = trace
    engines = {"reference": classifier, "challenger": classifier}
    alternate, alternate_bundle = sealed_challenger(spec, bundle, classifier, args.model_dir)
    if alternate:
        if adapter:
            alternate.adapter = classifier.adapter
        engines["challenger"] = alternate
        methods["challenger"] = configured_arms(alternate, spec.get("arm_policies"))["challenger"]
        current["challenger_bundle"] = alternate_bundle
    if not adapter and any(arm[3] for arm in methods.values()):
        raise ValueError("An adapted arm requires a verified adapter")
    cached = recorded_predictions(spec, current["standalone_bundle"]["manifest_sha256"], classifier.model.device)
    rescue_margin = spec.get("shared_review_rescue_margin")
    if rescue_margin is not None and (cached or not adapter or type(rescue_margin) not in (int, float)
                                      or not 0 < rescue_margin < 100):
        raise ValueError("Review rescue requires fresh, paired base and adapted calls with a positive margin")
    if cached:
        current["recorded_reference"] = {**spec["recorded_reference"], "panels": sorted(cached)}
    reference_policy = spec.get("arm_policies", {}).get("reference", {})
    scope_policy = spec.get("arm_policies", {}).get("challenger", {})
    role_agreement = scope_policy == {"retrieval_mode": ROLE_AGREEMENT_MODE, "permutation_options": True}
    role_retry = role_agreement or scope_policy == {"retrieval_mode": ROLE_REVIEW_MODE}
    if scope_policy.get("retrieval_mode") in REVIEW_MODES and not role_retry:
        raise ValueError("Role retries require a supported confirmation policy")
    if role_retry and (reference_policy != {"retrieval_mode": "baseline"} or alternate or rescue_margin):
        raise ValueError("The role retry requires the original unmodified scorer and options")
    prefix_package = spec.get("verify_prefix_cache_package", False)
    if prefix_package:
        if not alternate or any(policy != {"retrieval_mode": "baseline"} for policy in (reference_policy, scope_policy)):
            raise ValueError("The prefix package requires two otherwise identical sealed inference policies")
        current["prefix_cache_package"] = {}
    compatibility_package = spec.get("verify_explicit_compatibility_package", False)
    if compatibility_package:
        if not alternate or any(policy != {"retrieval_mode": "baseline"} for policy in (reference_policy, scope_policy)):
            raise ValueError("The compatibility package requires identical sealed inference policies")
        current["explicit_compatibility_package"] = {}
    field_agreement = scope_policy == {"retrieval_mode": FIELD_AGREEMENT_MODE}
    if field_agreement:
        if reference_policy != {"retrieval_mode": "baseline"} or alternate or adapter:
            raise ValueError("Field agreement requires the unmodified semantic reference")
        current["field_agreement_changes"] = {}
    kind_package = spec.get("verify_article_kind_package", False)
    if kind_package:
        if not alternate or cached or scope_policy != reference_policy or scope_policy != {"retrieval_mode": "baseline"}:
            raise ValueError("The article-kind comparison requires the unmodified policies of both packages")
        current["article_kind_package"] = {}
    interface_package = spec.get("verify_article_interface_package", False)
    if interface_package:
        if not alternate or cached or scope_policy != reference_policy or scope_policy != {"retrieval_mode": "baseline"}:
            raise ValueError("Article interface checks require identical original standalone policies")
        current["article_interface_package"] = {}
    mortise_package = spec.get("verify_rated_mortise_package", False)
    if mortise_package:
        if not alternate or cached or reference_policy != scope_policy or scope_policy != {"retrieval_mode": "baseline"}:
            raise ValueError("Rated mortise package comparison requires both original standalone policies")
        current["rated_mortise_package"] = {}
    legacy_package = spec.get("verify_confirmed_legacy_package", False)
    certified_package = spec.get("verify_certified_hardware_package", False)
    if certified_package:
        if not alternate or scope_policy != reference_policy or scope_policy != {"retrieval_mode": "baseline"}:
            raise ValueError("The certified hardware comparison requires identical standalone policies")
        current["certified_hardware_package"] = {}
    tool_package = spec.get("verify_tool_function_package", False)
    if tool_package:
        if not alternate or scope_policy != {"retrieval_mode": "baseline"} or scope_policy != reference_policy:
            raise ValueError("The powered tool comparison requires the same standalone policy")
        current["tool_function_package"] = {}
    if legacy_package:
        if not alternate or scope_policy != reference_policy or scope_policy != {"retrieval_mode": "baseline"}:
            raise ValueError("Legacy package checks require identical standalone policies")
        current["confirmed_legacy_package"] = {}
    language_fallback = spec.get("catalog_language_fallback", False)
    language_metadata = spec.get("verify_catalog_language_metadata", False)
    language_trial = language_fallback or language_metadata
    if language_trial:
        if (reference_policy != {"retrieval_mode": "baseline"} or scope_policy != reference_policy
                or adapter or rescue_margin or spec.get("review_shortlist")
                or bool(alternate) != language_metadata or (language_fallback and language_metadata)):
            raise ValueError("Language experiments require two otherwise identical unadapted runtime policies")
        language_of = import_module("breadth_trial_runtime.ingest").language_of
        current["catalog_language_fallback"] = {}
        if language_fallback:
            locale_evidence = CatalogLanguage(classifier.catalog)
        else:
            base_files = manifest["artifacts"]
            altered_files = alternate.manifest["artifacts"]
            differences = {name for name in base_files.keys() | altered_files.keys()
                           if base_files.get(name, {}).get("sha256") != altered_files.get(name, {}).get("sha256")}
            if differences != {"runtime/classifier.py", "runtime/catalog_language.py",
                               "tests/test_catalog_language_metadata.py"}:
                raise ValueError("Expected only the sealed language metadata and its tests to differ")
    elif any(panel.get("hide_declared_language") for panel in spec["panels"].values()):
        raise ValueError("Only the controlled language experiment can mask language declarations")
    reuse_original_context = (isinstance(model_views.get("challenger"), RepeatedLeafOptions)
                              and scope_policy == {**reference_policy, "repeated_leaf_options": True})
    review_only = next((name for name in ("sparse_part_review", "compatibility_only_review")
                        if scope_policy == {**reference_policy, name: True}), None)
    if reference_policy != {"retrieval_mode": "baseline"}:
        review_only = None
    tabular_metadata_only = scope_policy == {**reference_policy, "tabular_metadata_options": True}
    if isinstance(model_views.get("challenger"), TabularMetadataOptions) and not tabular_metadata_only:
        raise ValueError("Tabular metadata removal must be the only arm difference")
    legacy_search = {"retrieval_mode": "legacy_article_normalized"}
    scoped_legacy_search = {**legacy_search, "legacy_article_options": "confirmed_alias"}
    confirmed_legacy_search = {"retrieval_mode": "legacy_article_confirmed", "legacy_article_options": "confirmed_article"}
    legacy_search_only = (scope_policy in (legacy_search, scoped_legacy_search, confirmed_legacy_search)
                          and reference_policy == {"retrieval_mode": "baseline"} and alternate is None)
    legacy_evidence_only = (scope_policy == {**reference_policy, "legacy_article_options": True}
                            and reference_policy == {"retrieval_mode": "legacy_article_normalized"}
                            and alternate is None)
    review_shortlist = None
    if review_mode := spec.get("review_shortlist"):
        mode = "structured_machine_function" if review_mode == "offered_machine_function" else "baseline"
        baseline_arms = {arm: {"retrieval_mode": mode} for arm in ("reference", "challenger")}
        if adapter or cached or alternate or spec["arm_policies"] != baseline_arms:
            raise ValueError("Alternate shortlists require one unchanged classifier and a fresh shared reference call")
        policies = {True: ReviewShortlist, "ambiguous_pair": AmbiguousReviewPair,
                    "corroborated_pair": CorroboratedReviewPair,
                    "explicit_variant": ExplicitVariantReview,
                    "independent_field_choice": IndependentFieldChoice, "offered_material_choice": OfferedMaterialChoice,
                    "offered_interface_choice": OfferedInterfaceChoice,
                    "offered_machine_function": OfferedMachineFunction, "article_kind_review": ArticleKindReview,
                    "corroborated_article_role": OfferedCorroboratedRole,
                    "article_kind_identity_review": lambda engine: ArticleKindReview(engine, "article_kind_identity")}
        if review_mode not in policies:
            raise ValueError("Unknown shortlist review policy")
        review_shortlist = policies[review_mode](classifier)
    diagnostics = folder / f"diagnostics-{number:02}.jsonl"
    all_paired = True
    case_ranges = spec.get("native_case_ranges", {})
    if case_ranges and (not (prefix_package or compatibility_package) or set(case_ranges) - set(spec["panels"])):
        raise ValueError("Native case ranges require a sealed prefix equivalence comparison")
    with diagnostics.open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse_file, classifier, manifest, folder)
            if len(rows) != panel["count"]:
                raise ValueError("The evaluation panel is smaller than predeclared")
            if suite in case_ranges:
                bounds = case_ranges[suite]
                if (not panel.get("native_review") or not isinstance(bounds, list) or len(bounds) != 2
                        or any(type(value) is not int for value in bounds) or not 0 <= bounds[0] < bounds[1] <= len(rows)):
                    raise ValueError("A native case range must select a nonempty interval in the original panel")
                rows = rows[bounds[0]:bounds[1]]
            current["panels"][suite] = {
                "target": len(rows), "paired": 0,
                "dataset_sha256": panel["native_review"]["sha256"] if panel.get("native_review") else panel["sha256"],
                "label": panel.get("label", "New breadth panel" if suite == "breadth" else "Development guard"),
                "evidence_kind": "native provisional" if panel.get("native_review") else panel.get("split", "synthetic development"),
                "unresolved": sum(row.get("validation_status") == "unresolved" for row in rows),
                "groups": len({row["group"] for row in rows}),
                "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                "branches": len({row["expected"].split("/", 1)[0] for row in rows if row["expected"]}),
                **({"case_range": case_ranges[suite], "full_panel_count": panel["count"]} if suite in case_ranges else {}),
            }
            language_stats = Counter()
            legacy_stats = Counter()
            certified_stats = Counter()
            tool_stats = Counter()
            kind_stats = Counter()
            interface_stats = Counter()
            mortise_stats = Counter()
            agreement_stats = Counter()
            prefix_stats = Counter()
            compatibility_stats = Counter()
            if prefix_package:
                current["prefix_cache_package"][suite] = prefix_stats
            if compatibility_package:
                current["explicit_compatibility_package"][suite] = compatibility_stats
            if field_agreement:
                current["field_agreement_changes"][suite] = agreement_stats
            if certified_package:
                current["certified_hardware_package"][suite] = certified_stats
            if tool_package:
                current["tool_function_package"][suite] = tool_stats
            if kind_package:
                current["article_kind_package"][suite] = kind_stats
            if interface_package:
                current["article_interface_package"][suite] = interface_stats
            if mortise_package:
                current["rated_mortise_package"][suite] = mortise_stats
            if legacy_package:
                current["confirmed_legacy_package"][suite] = legacy_stats
            if language_trial:
                current["catalog_language_fallback"][suite] = language_stats
            for row in rows:
                if not available():
                    all_paired = False
                    break
                product = products[row["id"]]
                if language_trial:
                    if panel.get("hide_declared_language"):
                        product = replace(product, language=language_of(article_language_text(product.evidence)))
                    language_stats["cases"] += 1
                    language_stats["initially_und"] += product.language == "und"
                amended_product = product
                if language_fallback:
                    amended_product = locale_evidence.assign(product)
                    language_stats["inferred"] += amended_product.language != product.language
                    if panel.get("hide_declared_language"):
                        expected_language = row["language"].split("-", 1)[0]
                        for side, item in (("reference", product), ("challenger", amended_product)):
                            tag = item.language.split("-", 1)[0]
                            language_stats[f"{side}_correct"] += tag == expected_language
                            language_stats[f"{side}_wrong"] += tag not in {"und", expected_language}
                expected = row["expected"]
                if expected and (expected not in classifier.catalog.nodes or expected.count("/") != 3):
                    raise ValueError("An expected label falls outside the pinned catalog")
                original = reference_result = None
                for method, (search, config, instructions, adapted, direct) in methods.items():
                    evaluated = product if method == "reference" else amended_product
                    observed_language = evaluated.language
                    unchanged_language = (method == "challenger" and language_fallback and evaluated is product)
                    recorded = cached.get(suite, {}).get(row["id"])
                    unchanged_context = (method == "challenger" and reuse_original_context and recorded
                                         and not affects_candidates(classifier.catalog, recorded["candidates"]))
                    unchanged_review = (method == "challenger" and review_only and alternate is None
                                        and not direct[1].choose(evaluated))
                    unchanged_legacy = (method == "challenger" and legacy_search_only and search.query(evaluated) is None)
                    unchanged_legacy_evidence = (method == "challenger" and legacy_evidence_only
                                                 and focused_article_evidence(evaluated.evidence) is None)
                    unchanged_tabular = (method == "challenger" and tabular_metadata_only
                                         and not uses_tabular_metadata(evaluated))
                    unchanged_policy = unchanged_review or unchanged_legacy or unchanged_legacy_evidence or unchanged_tabular
                    saved = recorded if method == "reference" or unchanged_context else None
                    if unchanged_context:
                        current["unchanged_candidate_context_replays"] = current.get(
                            "unchanged_candidate_context_replays", 0) + 1
                    rescue = rescue_margin is not None and method == "challenger"
                    if unchanged_policy:
                        status, leaf, original_info = original
                        info = {**original_info, "seconds": None, "model_seconds": None}
                        counter = (f"unchanged_{review_only.removesuffix('_review')}_review_replays" if unchanged_review else
                                   "unchanged_legacy_evidence_replays" if unchanged_legacy_evidence else
                                   "unchanged_tabular_metadata_replays" if unchanged_tabular else
                                   "unchanged_legacy_article_replays")
                        current[counter] = current.get(counter, 0) + 1
                    elif unchanged_language:
                        status, leaf, original_info = original
                        info = {**original_info, "seconds": None, "model_seconds": None}
                        language_stats["unchanged_replays"] += 1
                    elif role_retry and method == "challenger" and (
                        original[0] != "needs_review" or len(original[2]["candidates"]) != REFERENCE_WIDTH
                    ):
                        status, leaf, original_info = original
                        info = {**original_info, "seconds": None, "model_seconds": None,
                                "review_rescue": "preserved_without_second_stage"}
                        staged[suite]["preserved_without_second_stage"] += 1
                    elif rescue and (original[0] != "needs_review" or not original[2]["candidates"]):
                        status, leaf, recorded_info = original
                        info = {**recorded_info, "review_rescue": "not_attempted"}
                        staged[suite]["preserved_without_second_stage"] += 1
                    elif review_shortlist and method == "challenger":
                        result, info = review_shortlist.retry(product, reference_result, original[2])
                        status, leaf = predicted(result)
                        stages = staged[suite]
                        stages[info["review_rescue"]] += 1
                        if second_stage := info.get("second_stage"):
                            stages["second_stage_attempts"] += 1
                            stages["second_stage_model_calls"] += second_stage["model_called"]
                            calls[method] += second_stage["model_called"]
                    elif saved:
                        if (saved["expected"], saved["group"]) != (expected, row["group"]):
                            raise ValueError("Recorded label or group differs from the selected example")
                        status, leaf = saved["status"], saved["prediction"]
                        info = {"candidates": saved["candidates"], "seconds": None, "model_seconds": None,
                                "margin": saved.get("margin"),
                                "resolver": next((key for key in RESOLVER_TYPES if saved.get(key)), None)}
                    else:
                        engine = engines[method]
                        engine.search, engine.config, engine.instructions = search, config, instructions
                        engine.model = model_views.get(method, base_model)
                        if isinstance(engine.model, (XMLContextOptions, StructuredEvidenceOptions, LegacyArticleOptions,
                                                     TabularMetadataOptions)):
                            engine.model.prepare(evaluated)
                        if isinstance(engine.model, (CatalogAliasOptions, LocalizedCatalogOptions, LocaleCompactOptions, RepeatedLeafOptions,
                                                     OptionEvidenceTerms)):
                            engine.model.prepare(engine, evaluated)
                        if isinstance(engine.search, FamilySearch):
                            engine.search.last = None
                        context = base_model.model.disable_adapter() if adapter and not adapted else nullcontext()
                        with context:
                            if method in recovery_arms:
                                result, info = predict_with_review_recovery(engine, evaluated, direct, model_views[method], base_model)
                            else:
                                result, info = predict(engine, evaluated, direct)
                        status, leaf = predicted(result)
                        if prefix_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                prefix_stats["compared"] += 1
                                prefix_stats["same_result"] += result == matching
                                prefix_stats["same_shortlist"] += info["candidates"] == original[2]["candidates"]
                                if cache := info.get("prefix_cache"):
                                    prefix_stats[cache["route"]] += 1
                        if compatibility_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                compatibility_stats["compared"] += 1
                                if not info.get("explicit_compatibility_review"):
                                    if result != matching or info["candidates"] != original[2]["candidates"]:
                                        raise ValueError("The package changed an unrelated output or shortlist")
                                    compatibility_stats["unchanged_outside_scope"] += 1
                                else:
                                    before, = matching["Classification"]
                                    corrected = {**before, "Status": "needs_review", "Confidence": None,
                                                 "Reason": {"Code": "insufficient_information"},
                                                 "EzBaseClassification": None}
                                    if (result != {**matching, "Classification": [corrected]} or info["candidates"]
                                            or before["Status"] not in {"classified", "needs_review"}):
                                        raise ValueError("The explicit compatibility change violates the review contract")
                                    compatibility_stats["guarded"] += 1
                                    compatibility_stats["positive_interventions"] += expected is not None
                                    compatibility_stats["converted_to_review"] += before["Status"] == "classified"
                        if field_agreement and method == "challenger":
                            before, after = original[2]["candidates"], info["candidates"]
                            if before != after:
                                if (len(before) != classifier.config["hybrid_limit"] or len(after) != len(before)
                                        or before[:-1] != after[:-1]):
                                    raise ValueError("Field agreement changed protected candidate positions")
                                agreement_stats["changed_shortlist"] += 1
                                agreement_stats["extra_exact_option"] += bool(expected and expected in after and expected not in before)
                                agreement_stats["lost_exact_option"] += bool(expected and expected in before and expected not in after)
                            agreement_stats["changed_outcome"] += (status, leaf) != original[:2]
                        if tool_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                prior, ranked = original[2]["candidates"], info["candidates"]
                                supported = (alternate.series_search.supported_leaf(product)
                                             if alternate.series_search is not None else None)
                                if supported is None or original[2]["model_seconds"] is None:
                                    if prior != ranked or matching != result:
                                        raise ValueError("The powered tool rule changed a result outside its scope")
                                    tool_stats["unchanged_outside_scope"] += 1
                                else:
                                    tool_stats["within_scope"] += 1
                                if prior != ranked:
                                    if len(prior) != len(ranked) or ranked != [*prior[:2], supported, *prior[2:-1]]:
                                        raise ValueError("The powered tool rule changed protected shortlist ranks")
                                    tool_stats["changed_shortlist"] += 1
                                if recovered := info.get("tool_function_recovery"):
                                    if (recovered != supported or recovered != leaf or recovered not in ranked
                                            or info["model_seconds"] is None):
                                        raise ValueError("The powered tool recovery was not uniquely supported and offered")
                                    tool_stats["recovered"] += 1
                                    tool_stats["correct_recoveries"] += recovered == expected
                                tool_stats["changed_outcome"] += matching != result
                        if kind_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                before, = matching["Classification"]
                                after, = result["Classification"]
                                previous = original[2]["candidates"]
                                second = info.get("second_stage")
                                if second:
                                    candidates = second["candidates"]
                                    if (before["Status"] != "needs_review" or original[2]["model_seconds"] is None
                                            or before["Reason"] not in ({"Code": "no_supported_candidate"},
                                                                        {"Code": "ambiguous_product"})
                                            or len(candidates) != len(previous) + 1
                                            or candidates[:-1] != previous):
                                        raise ValueError("The retry did not preserve the eligible original options")
                                    calls[method] += second["model_called"]
                                    kind_stats["second_stage_inferences"] += second["model_called"]
                                if matching == result:
                                    if info["candidates"] != previous:
                                        raise ValueError("An unchanged article returned a different shortlist")
                                    kind_stats["unchanged_payload"] += 1
                                else:
                                    revised = {**before, "Status": "classified", "Reason": None,
                                               "EzBaseClassification": after["EzBaseClassification"]}
                                    if (not second or not second["model_called"] or leaf != second["candidates"][-1]
                                            or result != {**matching, "Classification": [revised]}):
                                        raise ValueError("The retry changed something beyond its approved output")
                                    kind_stats["changed_payload"] += 1
                                    kind_stats["correct_changed"] += leaf == expected
                        if interface_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                prior = original[2]["candidates"]
                                if prior != info["candidates"]:
                                    raise ValueError("Article interface validation changed the shortlist")
                                if supported := info.get("declared_interface_correction"):
                                    before, = matching["Classification"]
                                    after, = result["Classification"]
                                    revised = {**before, "EzBaseClassification": after["EzBaseClassification"]}
                                    if (before["Status"] != "classified" or original[2]["model_seconds"] is None
                                            or (info["model_choice"], info["margin"]) != (
                                                original[2]["model_choice"], original[2]["margin"])
                                            or supported != leaf or leaf not in prior or leaf == original[1]
                                            or result != {**matching, "Classification": [revised]}):
                                        raise ValueError("The declared interface changed an unrelated result field")
                                    interface_stats["corrected"] += 1
                                    interface_stats["correct_corrections"] += leaf == expected
                                elif result != matching:
                                    raise ValueError("An article interface decision changed without the guard")
                                else:
                                    interface_stats["unchanged_payload"] += 1
                        if mortise_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                prior, revised = original[2]["candidates"], info["candidates"]
                                if prior == revised:
                                    if matching != result:
                                        raise ValueError("An unrelated rated mortise result changed")
                                    mortise_stats["identical_payload"] += 1
                                else:
                                    supported = alternate.series_search.locks.choose(product)
                                    if (not supported or not original[2]["model_seconds"] or supported in prior
                                            or revised != [supported, *prior[:-1]]):
                                        raise ValueError("The package changed protected rated mortise ranks")
                                    mortise_stats["qualified_offer"] += 1
                                    mortise_stats["classification_changed"] += matching != result
                                    mortise_stats["changed_to_exact"] += matching != result and leaf == expected
                        if certified_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                if info["candidates"] != original[2]["candidates"]:
                                    raise ValueError("The certified hardware candidate changed the shortlist")
                                if result == matching:
                                    certified_stats["unchanged"] += 1
                                else:
                                    before, = matching["Classification"]
                                    after, = result["Classification"]
                                    recovered = info.get("certified_hardware")
                                    recovered_fields = {**before, "Status": "classified", "Reason": None,
                                                        "EzBaseClassification": after["EzBaseClassification"]}
                                    allowed_reason = before["Reason"] in ({"Code": "ambiguous_product"},
                                                                          {"Code": "no_supported_candidate"})
                                    if (before["Status"] != "needs_review" or not allowed_reason
                                            or original[2]["model_seconds"] is None or leaf != recovered
                                            or recovered not in info["candidates"]
                                            or recovered != alternate.certified_hardware.choose(product)
                                            or result != {**matching, "Classification": [recovered_fields]}):
                                        raise ValueError("Certified hardware changed output outside an offered semantic review")
                                    certified_stats["recovered"] += 1
                                    certified_stats["correct_recoveries"] += expected == leaf
                                    certified_stats["incorrect_recoveries"] += bool(expected and expected != leaf)
                                    certified_stats["unresolved_recoveries"] += row.get("validation_status") == "unresolved"
                                    certified_stats["insufficient_recoveries"] += (
                                        expected is None and row.get("validation_status") != "unresolved")
                        if legacy_package:
                            if method == "reference":
                                reference_result = result
                            else:
                                focused = focused_article_evidence(product.evidence, "confirmed_article")
                                if focused is None:
                                    matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"]}
                                    if result != matching or info["candidates"] != original[2]["candidates"]:
                                        raise ValueError("A record outside the confirmed legacy scope changed")
                                    legacy_stats["unchanged_outside_scope"] += 1
                                else:
                                    legacy_stats["inside_scope"] += 1
                        if legacy_evidence_only and method == "challenger" and info["candidates"] != original[2]["candidates"]:
                            raise ValueError("Focused evidence changed the ordered ranked options")
                        if isinstance(engine.model, LegacyArticleOptions) and info["model_seconds"] is not None:
                            info["legacy_article_options_applied"] = engine.model.article is not None
                        if language_metadata:
                            observed_language = result["InputLanguage"]
                            if method == "reference":
                                reference_result = result
                            else:
                                matching = {**reference_result, "ReleaseVersion": result["ReleaseVersion"],
                                            "InputLanguage": observed_language}
                                if result != matching or info["candidates"] != original[2]["candidates"]:
                                    raise ValueError("The metadata candidate changed classification or ranking")
                                changed = observed_language != reference_result["InputLanguage"]
                                if changed and reference_result["InputLanguage"] != "und":
                                    raise ValueError("The metadata candidate overwrote a known input language")
                                language_stats["inferred"] += changed
                                language_stats["classification_unchanged"] += 1
                            if panel.get("hide_declared_language"):
                                expected_tag = row["language"].split("-", 1)[0]
                                tag = observed_language.split("-", 1)[0]
                                language_stats[f"{method}_correct"] += tag == expected_tag
                                language_stats[f"{method}_wrong"] += tag not in {"und", expected_tag}
                        if isinstance(engine.model, AlternateLetterOptions) and info["model_seconds"] is not None:
                            info["alternate_letter_options"] = engine.model.last
                        if isinstance(engine.model, PermutationOptions) and info["model_seconds"] is not None:
                            info["option_order"] = engine.model.last
                        if isinstance(engine.model, PrefixCacheOptions) and info["model_seconds"] is not None:
                            info["prefix_cache"] = engine.model.last
                        if isinstance(engine.model, ConditionalChoicePrior):
                            if info["candidates"] != original[2]["candidates"]:
                                raise ValueError("A score correction changed the shortlist")
                            if info["model_seconds"] is not None:
                                info["conditional_choice_prior"] = engine.model.last
                        if isinstance(engine.model, TabularMetadataOptions):
                            if info["candidates"] != original[2]["candidates"]:
                                raise ValueError("Removing commercial metadata changed the shortlist")
                            if info["model_seconds"] is not None:
                                info["tabular_metadata"] = engine.model.last
                        if isinstance(engine.model, OptionEvidenceTerms):
                            if method == "challenger" and info["candidates"] != original[2]["candidates"]:
                                raise ValueError("Literal option evidence changed the ordered shortlist")
                            info["option_evidence_terms"] = engine.model.applied
                        if isinstance(engine.model, BinaryOptions) and info["model_seconds"] is not None:
                            info["binary_scores"] = engine.model.last
                        if isinstance(engine.model, ScoringTrace) and info["model_seconds"] is not None:
                            info["score_trace"] = engine.model.last
                        if isinstance(engine.model, ArticleContextOptions) and info["model_seconds"] is not None:
                            info["article_context_filtered"] = engine.model.applied
                        if isinstance(engine.model, NumericOptions) and info["model_seconds"] is not None:
                            info["numeric_scores"] = engine.model.last
                        if isinstance(engine.model, XMLContextOptions) and info["model_seconds"] is not None:
                            info["xml_context_filtered"] = engine.model.applied
                        if isinstance(engine.model, LocalizedCatalogOptions) and info["model_seconds"] is not None:
                            info["localized_option_language"] = engine.model.applied
                        if isinstance(engine.model, StructuredEvidenceOptions) and info["model_seconds"] is not None:
                            info["structured_evidence"] = engine.model.applied
                        if isinstance(engine.model, RepeatedLeafOptions) and info["model_seconds"] is not None:
                            info["repeated_leaf_context"] = engine.model.applied
                        if isinstance(engine.search, FamilySearch):
                            info["family_search"] = engine.search.last
                        if (result["ProductId"], result["Source"]["Locator"], result["ReleaseVersion"]) != (
                            product.product_id, product.location, engine.manifest["release_id"]
                        ):
                            raise ValueError("The classifier changed the product identity, locator or release")
                        if role_retry and method == "challenger":
                            original_status, original_leaf, before = original
                            additions = set(info["candidates"]) - set(before["candidates"])
                            protected = [path for path in info["candidates"] if path not in additions]
                            if (protected != before["candidates"][:REFERENCE_WIDTH - len(additions)]
                                    or len(info["candidates"]) != REFERENCE_WIDTH):
                                raise ValueError("The role retry changed a protected option or shortlist width")
                            accepted = status == "classified" and leaf in additions
                            order = info.get("option_order")
                            if accepted and role_agreement:
                                choice = chr(ord("A") + info["candidates"].index(leaf))
                                accepted = bool(order and order["first_choice"] == order["reverse_choice"] == choice)
                            staged[suite]["second_stage_attempts"] += 1
                            staged[suite]["second_stage_model_calls"] += info["model_seconds"] is not None
                            staged[suite]["accepted"] += accepted
                            detail = {"status": status, "prediction": leaf, "margin": info["margin"],
                                      "added_candidates": sorted(additions), "option_order": order}
                            elapsed = sum(v for v in (before["seconds"], info["seconds"]) if v is not None)
                            model_times = [part["model_seconds"] for part in (before, info)
                                           if part["model_seconds"] is not None]
                            if not accepted:
                                status, leaf, info = original_status, original_leaf, before.copy()
                            info.update(seconds=elapsed, model_seconds=sum(model_times) if model_times else None,
                                        review_rescue="accepted" if accepted else "declined", second_stage=detail)
                        if rescue:
                            original_status, original_leaf, before = original
                            accepted = (status == "classified" and leaf in before["candidates"]
                                        and info["margin"] is not None and info["margin"] >= rescue_margin)
                            staged[suite]["second_stage_attempts"] += 1
                            staged[suite]["second_stage_model_calls"] += info["model_seconds"] is not None
                            staged[suite]["accepted"] += accepted
                            elapsed = before["seconds"] + info["seconds"]
                            model_times = [part["model_seconds"] for part in (before, info)
                                           if part["model_seconds"] is not None]
                            detail = {"status": status, "prediction": leaf, "margin": info["margin"]}
                            if not accepted:
                                status, leaf, info = original_status, original_leaf, before.copy()
                            info.update(seconds=elapsed, model_seconds=sum(model_times) if model_times else None,
                                        review_rescue="accepted" if accepted else "declined", second_stage=detail)
                    if not saved and not unchanged_language and not unchanged_policy:
                        if info["seconds"] is not None:
                            latencies[method].append(info["seconds"])
                        if not (review_shortlist and method == "challenger"):
                            calls[method] += info["model_seconds"] is not None
                    if method == "reference":
                        original = status, leaf, info
                        if review_shortlist:
                            reference_result = result
                    if resolver := info.get("resolver"):
                        resolutions[resolver][suite][method] += 1
                    if leaf and leaf not in classifier.catalog.nodes:
                        raise ValueError("A prediction falls outside the pinned catalog")
                    measure = (expected, leaf == expected, status, leaf, info["candidates"])
                    if row.get("validation_status") != "unresolved":
                        measurements[method][suite].append(measure)
                        if expected:
                            groups[method][suite][row["group"]].append(leaf == expected)
                    if suite == "breadth":
                        breakdowns[method][row["segment"]].append(measure)
                    output.write(json.dumps({
                        "suite": suite, "method": method, "id": row["id"], "expected": expected, "prediction": leaf,
                        "group": row["group"], "language": row.get("language"), "segment": row.get("segment"),
                        "status": status, "candidates": info["candidates"], "latency_seconds": info["seconds"],
                        "model_seconds": info["model_seconds"], "margin": info.get("margin"),
                        "option_order": info.get("option_order"),
                        "alternate_letter_options": info.get("alternate_letter_options"),
                        **({"prefix_cache": info["prefix_cache"]} if "prefix_cache" in info else {}),
                        "conditional_choice_prior": info.get("conditional_choice_prior"),
                        "tabular_metadata": info.get("tabular_metadata"),
                        "binary_scores": info.get("binary_scores"),
                        "score_trace": info.get("score_trace"),
                        "family_search": info.get("family_search"),
                        "review_recovered": info.get("review_recovered", False),
                        **({"certified_hardware": info.get("certified_hardware")} if certified_package else {}),
                        **({"tool_function_recovery": info.get("tool_function_recovery")} if tool_package else {}),
                        **({"declared_interface_correction": info.get("declared_interface_correction")}
                           if interface_package else {}),
                        "review_rescue": info.get("review_rescue"),
                        "second_stage": info.get("second_stage"),
                        "article_context_filtered": info.get("article_context_filtered"),
                        "numeric_scores": info.get("numeric_scores"),
                        "xml_context_filtered": info.get("xml_context_filtered"),
                        "legacy_article_options_applied": info.get("legacy_article_options_applied"),
                        "localized_option_language": info.get("localized_option_language"),
                        "structured_evidence": info.get("structured_evidence"),
                        "repeated_leaf_context": info.get("repeated_leaf_context"),
                        "option_evidence_terms": info.get("option_evidence_terms"),
                        "sibling_evidence_reserve": info.get("sibling_evidence_reserve"),
                        "evaluated_input_language": observed_language,
                        "language_unchanged_replay": unchanged_language,
                        "family_seen_in_prior_data": row.get("family_seen_in_prior_data"),
                        "recorded_reference": saved is not None or unchanged_language or unchanged_policy,
                        **{key: info.get("resolver") == key for key in RESOLVER_TYPES},
                        "validation_status": row.get("validation_status"),
                    }, ensure_ascii=False) + "\n")
                current["panels"][suite]["paired"] += 1
                publish(f"Paired {suite} evaluation · {current['panels'][suite]['paired']}/{len(rows)}")
            if language_metadata and language_stats["classification_unchanged"] != current["panels"][suite]["paired"]:
                raise ValueError("The metadata comparison did not validate every completed pair")
            if legacy_package and sum(legacy_stats.values()) != current["panels"][suite]["paired"]:
                raise ValueError("The package comparison did not validate every completed pair")
            if certified_package and certified_stats["unchanged"] + certified_stats["recovered"] != current["panels"][suite]["paired"]:
                raise ValueError("The certified hardware comparison did not validate every completed pair")
            output.flush()
            if not all_paired:
                break
    compact_counts = {name: {"calls": view.calls, "before_characters": view.before_characters,
                            "after_characters": view.after_characters}
                      for name, view in model_views.items() if isinstance(view, LocaleCompactOptions)}
    if compact_counts:
        current["locale_compact_options"] = compact_counts
    current.update(status="measured" if all_paired else "partial", finished_at=now())
    publish("Saved paired breadth and regression measurements", True)


if __name__ == "__main__":
    main()
