"""Classify one normalized product against a release snapshot."""

import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

from jsonschema import Draft202012Validator

from .catalog import Catalog, terms
from .ingest import LANGUAGE_TAG
from .retrieval import ProductSearch, evidence_terms
from .semantic import ABSTAIN, CHOICES, SemanticModel, comparison_messages, messages


def load_json(path):
    return json.loads(path.read_bytes())


class Classifier:
    def __init__(self, bundle, model_dir=None, device="auto", *, method=None, adapter=None, policy=None):
        self.bundle = Path(bundle)
        self.manifest = load_json(self.bundle / "manifest.json")
        self.config = load_json(policy or self.bundle / "resources/policy.json")
        self.reference = load_json(self.bundle / "model/reference.json")
        if self.reference not in self.manifest["models"]:
            raise ValueError("Model reference differs from the release manifest")
        relative_catalog = self.manifest["catalog"]["path"]
        catalog_path = self.bundle / relative_catalog
        artifacts = self.manifest.get("artifacts", {})
        if relative_catalog in artifacts:
            with catalog_path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != artifacts[relative_catalog]["sha256"]:
                    raise ValueError("Catalog checksum differs from the release manifest")
        self.catalog = Catalog(catalog_path)
        if self.catalog.version != self.manifest["catalog"]["version"]:
            raise ValueError("Bundle manifest references a different catalog version")
        self.instructions = (self.bundle / "instructions/classify.md").read_text()
        self.validator = Draft202012Validator(load_json(self.bundle / "schemas/product-result.schema.json"))
        self.method = method or self.config["method"]
        self.search = None
        self.device = device
        self.model_dir = model_dir
        self.adapter = adapter
        self.model = None
        self.model_failed = False

    def warm(self):
        if self.method in {"lexical-v2", "semantic-hybrid", "semantic-fusion"}:
            self.search = ProductSearch(self.catalog)
        else:
            self.catalog.build_index(self.method != "lexical")
        if self.method.startswith("semantic"):
            if self.model_dir is None:
                raise FileNotFoundError("Pass --model-dir or set AGENTTRAINED_MODEL_DIR to the pinned checkpoint")
            self.model = SemanticModel(self.model_dir, self.reference, self.device, self.adapter)

    def finish(self, product, status, reason=None, detail=None, requested="nl-NL"):
        result = {
            "SchemaVersion": "1.0.0", "ReleaseVersion": self.manifest["release_id"],
            "SupplierId": product.supplier_id, "ProductId": product.product_id,
            "InputLanguage": product.language,
            "Source": {"File": product.source, "Locator": product.location},
            "Classification": [{
                "ClassificationSystem": "EZ-base", "ClassificationVersion": self.catalog.version,
                "ModelVersion": self.reference["id"] if self.method.startswith("semantic") else "none",
                "Status": status, "Confidence": None, "EzBaseClassification": detail,
                "RequestedDescriptionLanguage": requested,
                "Reason": {"Code": reason} if reason else None,
            }],
        }
        self.validator.validate(result)
        return result

    def classify(self, product, requested="nl-NL"):
        if not LANGUAGE_TAG.fullmatch(requested):
            raise ValueError("Expected a BCP 47 description-language tag")
        started = perf_counter()
        diagnostics = {"candidates": [], "model_seconds": None, "margin": None, "model_choice": None}

        def outcome(status, reason=None, detail=None):
            result = self.finish(product, status, reason, detail, requested)
            return result, {**diagnostics, "seconds": perf_counter() - started}

        if product.reason:
            return outcome("error" if product.reason == "input_unreadable" else "invalid_input", product.reason)
        if not terms(product.evidence):
            return outcome("needs_review", "insufficient_information")
        if self.method.startswith("semantic") and self.model is None and not self.model_failed:
            try:
                self.warm()
            except Exception as error:
                self.model_failed = True
                print(f"Local model initialization failed ({type(error).__name__}): {error}", file=sys.stderr)
        if self.model_failed:
            return outcome("error", "model_unavailable")
        if self.search is not None or self.method == "lexical-v2":
            if self.search is None:
                self.warm()
            ranked = self.search.retrieve(product.evidence, self.config.get("hybrid_limit", 8), product.language)
        else:
            ranked = self.catalog.retrieve(product.evidence, self.config["candidate_limit"], self.method != "lexical")
        diagnostics["candidates"] = [leaf for leaf, _ in ranked]
        if self.method == "semantic-fusion" and len(evidence_terms(product.evidence)) < 2:
            if not ranked or not any(
                evidence_terms(product.evidence) == evidence_terms(label)
                for label in self.catalog.nodes[ranked[0][0]].values()
            ):
                return outcome("needs_review", "insufficient_information")
        if not ranked or ranked[0][1] < self.config["minimum_retrieval_score"]:
            return outcome("needs_review", "insufficient_information")
        if self.method.startswith("semantic"):
            try:
                if self.method == "semantic-hybrid":
                    instructions = (self.bundle / "instructions/compare.md").read_text()
                    conversation = comparison_messages(instructions, product.evidence, self.catalog,
                                                       diagnostics["candidates"], product.language)
                else:
                    conversation = messages(self.instructions, product.evidence, self.catalog, diagnostics["candidates"])
                scores, seconds = self.model.choose(conversation, len(ranked))
                if not all(isfinite(score) for score in scores.values()):
                    raise ValueError("Non-finite model choice score")
                if self.method == "semantic-hybrid":
                    factor = self.config.get("hybrid_lexical_weight", 0.65)
                    top_score = ranked[0][1]
                    for letter, (_, score) in zip(CHOICES, ranked):
                        scores[letter] += factor * max(-4.0, score - top_score)
                if self.method == "semantic-fusion":
                    lexical_weight = self.config["fusion_lexical_weight"]
                    top_score = ranked[0][1]
                    for letter, (_, score) in zip(CHOICES, ranked):
                        scores[letter] += lexical_weight * (score - top_score)
                    scores[ABSTAIN] -= min(self.config["fusion_abstain_bias_cap"],
                                           self.config["fusion_abstain_bias_scale"] * top_score)
                ordered = sorted(scores, key=scores.get, reverse=True)
                choice, second = ordered[:2]
                margin = scores[choice] - scores[second]
                diagnostics.update(model_seconds=seconds, margin=margin, model_choice=choice)
                if choice == ABSTAIN:
                    return outcome("needs_review", "no_supported_candidate")
                if margin < self.config["minimum_model_margin"]:
                    return outcome("needs_review", "ambiguous_product")
                leaf = ranked[CHOICES.index(choice)][0]
            except Exception as error:
                print(f"Local model inference failed ({type(error).__name__})", file=sys.stderr)
                return outcome("error", "inference_failed")
        else:
            if len(ranked) > 1 and ranked[0][1] - ranked[1][1] <= self.config["minimum_lexical_margin"]:
                return outcome("needs_review", "ambiguous_product")
            leaf = ranked[0][0]
        language = self.catalog.language(requested, leaf)
        if language is None:
            return outcome("needs_review", "description_language_unavailable")
        return outcome("classified", detail=self.catalog.result(leaf, language))
