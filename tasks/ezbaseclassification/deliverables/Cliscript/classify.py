"""Run the current EZ-base experimental reference through the local CLI."""

import argparse
from dataclasses import replace
from functools import cached_property
import json
from math import exp, isfinite
import os
from pathlib import Path
import sys


TASK = Path(__file__).resolve().parents[2]
ROOT = TASK.parents[1]
sys.path[:0] = [str(ROOT), str(TASK / "tools")]

from baseline import PROMPT, prompt
from breadth_retrieval import WeightedIndex
from framework.methodology.state import digest, read_json
from hill_evaluate import verify_checkpoint
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_rank_margin import choose
from teacher import RELEASE, RELEASE_HASH

sys.path.insert(0, str(RELEASE))

from runtime.archives import MAX_FILE
from runtime.catalog import Catalog, terms
from runtime.classifier import Classifier
from runtime.ingest import LANGUAGE_TAG, safe_parse
from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields
from runtime.semantic import ABSTAIN, CHOICES, SemanticModel
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.preview_input import iter_file_products
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_locale import CatalogChoiceLocale
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence import load_profile, runtime_identity
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import features
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.review_shortlist import ReviewShortlist
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import SoldSubjectEvidence


REVIEW_LIMIT = 10
REVIEW_SCHEMA = TASK / "deliverables/agenttrained/schemas/review-possibilities.schema.json"


def checked_file(path, sha256):
    path = ROOT / path
    if digest(path) != sha256:
        raise ValueError(f"Reference file checksum mismatch: {path}")
    return path


def load_reference(device="cpu"):
    checked_file(RELEASE / "manifest.json", RELEASE_HASH)
    selection = read_json(TASK / "TASK_STATE.json")["model_selection"]
    recipe = selection["experimental_recipe"]
    checkpoint = selection["reference_checkpoint"]
    if recipe["checkpoint"] != checkpoint or recipe["retrieval"] != "fused_eight":
        raise ValueError("The selected reference does not match the CLI preview recipe")
    checkpoint_dir = verify_checkpoint(checkpoint)
    manifest = read_json(checked_file(**selection["latest_catalog_coverage"]))
    inventory = read_json(checked_file(**manifest["configuration"]))
    relative = inventory["current_catalog"]
    catalog_path = checked_file(relative, inventory["inputs"][relative])
    catalog = Catalog(catalog_path)
    if catalog.version != manifest["catalog"]:
        raise ValueError("The preview catalog differs from the verified catalog")
    adapter_id = checkpoint["files"]["adapter_model.safetensors"][:8]
    release = f"ezbase-preview-{checkpoint['steps']}-{adapter_id}-{catalog.version[-8:]}"
    meta = {"name": f"Context {checkpoint['steps']}", "release": release, "model": recipe["label"],
            "catalog": catalog.version, "session": manifest["session"]}
    typed_locale = selection.get("catalog_choice_locale_candidate", {}).get("typed_choice_locale")
    calibration = None
    if descriptor := selection.get("preview_confidence"):
        identity = runtime_identity(device=device, reference=read_json(RELEASE / "model/reference.json"),
                                    recipe=recipe, catalog_sha256=inventory["inputs"][relative],
                                    typed_locale=typed_locale)
        calibration = load_profile(ROOT, descriptor.get("extended_output", descriptor), identity)
        if calibration is not None:
            meta["confidenceProfile"] = calibration.identifier
    return meta, recipe, catalog, checkpoint_dir, typed_locale, calibration


class ReferenceClassifier(Classifier):
    def __init__(self, meta, recipe, catalog, adapter, typed_locale, calibration, device):
        super().__init__(RELEASE, device=device, method="semantic-hybrid", adapter=adapter)
        self.base_reference = self.reference
        self.reference = {**self.reference, "id": meta["model"]}
        self.manifest = {**self.manifest, "release_id": meta["release"]}
        self.catalog = catalog
        self.recipe = recipe
        self.calibration = calibration
        schema = self.validator.schema
        review_schema = read_json(REVIEW_SCHEMA)
        self.validator = self.validator.evolve(schema={
            **schema,
            "properties": {**schema["properties"], **review_schema["properties"]},
            "allOf": [*schema.get("allOf", ()), review_schema],
        })
        self.sold_subject = SoldSubjectEvidence(catalog, terms) if recipe.get("sold_subject_review") is True else None
        self.confidence_context = (ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS,
                                                     include_inline=calibration.requires_inline)
                                   if calibration and calibration.requires_context else None)
        self.typed_locale = typed_locale
        self.choice_locale = CatalogChoiceLocale(catalog) if typed_locale else None
        self.instructions = PROMPT.read_text()
        self.lexical = ProductSearch(catalog)
        self.weighted = WeightedIndex(catalog, terms)
        self.roles = RoleRetrieval(catalog, self.lexical, "role_chars")

    def warm(self):
        model_path = ROOT / self.base_reference["download_path"]
        model = SemanticModel(model_path, self.base_reference, self.device)
        from peft import PeftModel

        # PEFT otherwise chooses an available accelerator independently of the base model.
        model.model = PeftModel.from_pretrained(model.model, self.adapter, local_files_only=True,
                                               torch_device=model.device).eval()
        self.model = model

    @cached_property
    def review_shortlist(self):
        return ReviewShortlist(self.catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)

    def review_possibilities(self, result, product, requested, menu, scores, wider_menu):
        if wider_menu != menu:
            symbols = CHOICES[:len(wider_menu)]
            conversation = prompt(product, self.catalog, wider_menu, self.instructions, symbols=symbols,
                                  unknown_choice_locales=self.recipe["catalog_option_aliases_for_unknown_language"])
            try:
                wider_scores, _ = self.model.choose(conversation, len(wider_menu))
                if wider_scores.keys() != set(symbols + ABSTAIN) or not all(map(isfinite, wider_scores.values())):
                    raise ValueError("Invalid scores for the review shortlist")
                menu, scores = wider_menu, wider_scores
            except Exception as failure:
                print(f"Extended review scoring failed: {failure}", file=sys.stderr)

        maximum = max(scores.values())
        weights = {symbol: exp(score - maximum) for symbol, score in scores.items()}
        total = sum(weights.values())
        ranked = sorted(zip(CHOICES, menu), key=lambda option: scores[option[0]], reverse=True)
        primary = result["Classification"][0]
        options = []
        for symbol, leaf in ranked:
            if len(options) >= 3 and weights[symbol] < weights[ABSTAIN]:
                break
            if language := self.catalog.language(requested, leaf):
                options.append({"Classification": {
                    "ClassificationSystem": primary["ClassificationSystem"],
                    "ClassificationVersion": primary["ClassificationVersion"],
                    "ModelVersion": primary["ModelVersion"],
                    "Confidence": weights[symbol] / total,
                    "ConfidenceMethod": "shortlist_softmax",
                    "EzBaseClassification": self.catalog.result(leaf, language),
                }})
        result["ClassificationPossibilties"] = options
        self.validator.validate(result)
        return result

    def classify(self, product, requested="nl-NL"):
        if product.reason:
            status = "error" if product.reason == "input_unreadable" else "invalid_input"
            return self.finish(product, status, product.reason, requested=requested)
        if not terms(product.evidence):
            return self.finish(product, "needs_review", "insufficient_information", requested=requested)
        row = {"evidence": product.evidence, "language": product.language}
        views = menu_views(self.weighted, row, terms, evidence_terms)
        menus = candidate_menus(row, views, self.lexical, self.roles, product_fields)
        menu = menus["fused_eight"]
        if not menu:
            return self.finish(product, "needs_review", "no_candidates", requested=requested)

        if self.model is None and not self.model_failed:
            try:
                self.warm()
            except Exception as failure:
                print(f"Local model initialization failed: {failure}", file=sys.stderr)
                self.model_failed = True
        if self.model_failed:
            return self.finish(product, "error", "model_unavailable", requested=requested)

        prompt_product = product
        if (product.language == "und" and self.choice_locale is not None
                and self.choice_locale.match(product.evidence) == self.typed_locale):
            prompt_product = replace(product, language=self.typed_locale)
        conversation = prompt(prompt_product, self.catalog, menu, self.instructions,
                              unknown_choice_locales=self.recipe["catalog_option_aliases_for_unknown_language"])
        try:
            scores, _ = self.model.choose(conversation, len(menu))
            if not all(isfinite(value) for value in scores.values()):
                raise ValueError("Non-finite model choice score")
        except Exception as failure:
            print(f"Local model inference failed: {failure}", file=sys.stderr)
            return self.finish(product, "error", "inference_failed", requested=requested)
        answer = max(scores, key=scores.get)
        leaf = choose({"menu": menu, "scores": scores, "answer": answer}, self.recipe["rank_margins"])["prediction"]
        if leaf is None:
            if answer == ABSTAIN:
                return self.finish(product, "needs_review", "no_supported_candidate", requested=requested)
            result = self.finish(product, "needs_review", "ambiguous_product", requested=requested)
            review_menu = menus["fused_twelve"][:REVIEW_LIMIT]
            if "kruipolie" in product.evidence.casefold():
                support, candidates = self.review_shortlist.proposals(product.evidence)
                if support == "penetrating oil with declared lubricant type":
                    review_menu = candidates[:REVIEW_LIMIT]
            return self.review_possibilities(result, prompt_product, requested, menu, scores, review_menu)
        language = self.catalog.language(requested, leaf)
        if language is None:
            return self.finish(product, "needs_review", "description_language_unavailable", requested=requested)
        pasted_fields = self.calibration and self.calibration.pasted_supplier_fields
        evidence = (confidence_evidence(product.evidence, terms)
                    if self.sold_subject is not None or pasted_fields else product.evidence)
        if self.sold_subject is not None and self.sold_subject.contradicts(product.evidence, evidence, leaf):
            return self.finish(product, "needs_review", "contradictory_product_context", requested=requested)
        result = self.finish(product, "classified", detail=self.catalog.result(leaf, language), requested=requested)
        if self.calibration is not None:
            if not pasted_fields:
                evidence = product.evidence
            observed = features(evidence, menu, scores, answer, self.catalog, terms, product_fields,
                                self.confidence_context)
            result["Classification"][0]["Confidence"] = self.calibration.probability(observed)
            self.validator.validate(result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="-", help="Path or - for stdin")
    parser.add_argument("--format", help="Override the file extension or identify the stdin format")
    parser.add_argument("--description-language", default="nl-NL")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--preview-info", action="store_true", help="Print the selected model and catalog")
    args = parser.parse_args()
    if not LANGUAGE_TAG.fullmatch(args.description_language):
        parser.error("--description-language must be a BCP 47 language tag")
    reference = load_reference(args.device)
    if args.preview_info:
        print(json.dumps(reference[0]))
        return
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    classifier = ReferenceClassifier(*reference, args.device)
    path = Path(args.input)
    suffix = "." + args.format.lower().lstrip(".") if args.format else path.suffix.lower()
    products = (safe_parse(sys.stdin.buffer.read(MAX_FILE + 1), "<stdin>", suffix) if args.input == "-"
                else iter_file_products(path, suffix))
    sys.stdout.write("[")
    for index, product in enumerate(products):
        if index:
            sys.stdout.write(",")
        result = classifier.classify(product, args.description_language)
        print("\n" + json.dumps(result, ensure_ascii=False, allow_nan=False), end="", flush=True)
    print("\n]")


if __name__ == "__main__":
    main()
