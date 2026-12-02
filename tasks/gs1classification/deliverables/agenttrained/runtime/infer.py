"""Experimental GS1 classifier with deterministic source ingestion and output validation."""

import argparse
from csv import Error as DelimitedError
from html.parser import HTMLParser
from itertools import islice
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

TASK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TASK / "tools"))
sys.path.insert(0, str(TASK / "assets/python/source-readers"))

from defusedxml.common import DefusedXmlException
from catalog import RELEASE, load_catalog
from diy_profile import PROFILE, check_draft, load_diy
from semantic import ABSTAIN, setup
from semantic_attributes import options, selection
from semantic_reranker import add_localized_titles, scores_in_chunks
from semantic_retrieval import description_head, normalize, query_vectors
from supplier_sources import source_rows
from trade_fields import (FIELDS, GDM_VERSION, GDSN_RULES_VERSION, MEASUREMENT_NAMES,
                          basic_fields, check_mass_pair, measurement_options)


class ProductText(HTMLParser):
    """Extract visible text from supplier descriptions without following references."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    @classmethod
    def clean(cls, value):
        parser = cls()
        parser.feed(value)
        parser.close()
        return " ".join(" ".join(parser.parts).split())


class Engine:
    def __init__(self, config, with_enrichment, requirements_profile, device="auto"):
        self.config = config
        self.catalog = load_catalog()
        if config.get("localized_titles"):
            add_localized_titles(self.catalog)
        self.profile = load_diy() if requirements_profile == PROFILE else None
        self.torch, self.tok, base = setup(config["revision"], device)
        from peft import PeftModel

        artifacts = self.torch.load(TASK / config["catalog_index"], map_location="cpu", weights_only=True)
        self.codes = artifacts["codes"]
        if sorted(self.catalog) != self.codes:
            raise ValueError("The installed catalog index does not match the pinned GPC codes")
        model_device = next(base.parameters()).device
        if "normalized_vectors" in artifacts:
            self.index = artifacts["normalized_vectors"].to(model_device)
            self.center = artifacts["center"].to(model_device)
            if self.index.shape != (len(self.codes), self.center.numel()):
                raise ValueError("The installed prototype index dimensions do not match the pinned catalog")
        else:
            raw = artifacts["vectors"].to(model_device)
            self.center = raw.mean(dim=0)
            self.index = normalize(self.torch, raw - self.center)
        self.evidence_gate = None
        if artifact := config.get("evidence_gate"):
            gate = self.torch.load(TASK / artifact, map_location=model_device, weights_only=True)
            weight, bias = gate["weight"], gate["bias"]
            cutoff = float(config["evidence_gate_cutoff"])
            if weight.shape != self.center.shape or bias.shape != (1,) or not 0 < cutoff < 1:
                raise ValueError("The installed evidence gate is incompatible with the query encoder")
            self.evidence_gate = weight, bias, cutoff
        self.verifier = PeftModel.from_pretrained(
            base, TASK / config["query_adapter"], adapter_name="query", torch_device="cpu",
            key_mapping={r"^layers\.": "model.layers."},
        ).eval()
        if config.get("secondary_query_adapter"):
            self.verifier.load_adapter(
                TASK / config["secondary_query_adapter"], adapter_name="query_secondary",
                torch_device="cpu", key_mapping={r"^layers\.": "model.layers."},
            )
        self.query = self.verifier.get_base_model().model
        self.with_enrichment = with_enrichment
        if with_enrichment:
            self.verifier.load_adapter(TASK / config["attribute_adapter"], adapter_name="attribute", torch_device="cpu")
            self.verifier.load_adapter(TASK / config["quantity_adapter"], adapter_name="quantity", torch_device="cpu")
        if config.get("reranker_adapter"):
            self.verifier.load_adapter(TASK / config["reranker_adapter"], adapter_name="brick", torch_device="cpu")
            if "reranker_lora_scale" in config:
                from peft.tuners.lora.layer import LoraLayer

                for layer in self.verifier.modules():
                    if isinstance(layer, LoraLayer) and "brick" in layer.scaling:
                        layer.set_scale("brick", config["reranker_lora_scale"])

    def classify(self, evidence, limit):
        menu, cosine = self.shortlist(evidence, limit, check_evidence=True)
        if not menu:
            return ABSTAIN
        if not self.config.get("rerank"):
            return menu[0]
        menu.append(ABSTAIN)
        scores = self.verify_menu(evidence, menu)
        return self.choose_brick(menu, cosine, scores)

    def choose_brick(self, menu, cosine, scores):
        scores[:-1] += self.config["rerank_weight"] * (cosine - cosine.mean())
        if "abstain_logit_bias" in self.config:
            scores[-1] += self.config["abstain_logit_bias"]
        ranking = scores.topk(2)
        if float(ranking.values[0] - ranking.values[1]) < self.config.get("brick_margin", 0):
            return ABSTAIN
        return menu[int(ranking.indices[0])]

    def shortlist(self, evidence, limit, *, check_evidence=False):
        self.tok.padding_side = "right"
        self.verifier.set_adapter("query")
        query = query_vectors(self.torch, self.tok, self.query, [evidence], self.center,
                              self.config["use_views"])
        if check_evidence and self.evidence_gate is not None:
            weight, bias, cutoff = self.evidence_gate
            if float((query @ weight + bias).sigmoid()) < cutoff:
                return [], None
        similarities = query @ self.index.T
        if self.config.get("secondary_query_adapter"):
            self.verifier.set_adapter("query_secondary")
            secondary = query_vectors(self.torch, self.tok, self.query, [evidence], self.center,
                                      self.config["use_views"])
            similarities = (similarities + secondary @ self.index.T) * 0.5
        depth = min(limit, self.config["depth"])
        cosine, indices = similarities[0].topk(depth)
        return [self.codes[ix] for ix in indices.tolist()], cosine

    def verify_menu(self, evidence, menu):
        self.tok.padding_side = "left"
        if self.config.get("reranker_adapter"):
            self.verifier.set_adapter("brick")
            scores = self.score_menu(evidence, menu)
            if "reranker_adapter_weight" in self.config:
                with self.verifier.disable_adapter():
                    base_scores = self.score_menu(evidence, menu)
                scores = self.torch.lerp(
                    base_scores, scores, self.config["reranker_adapter_weight"])
        else:
            with self.verifier.disable_adapter():
                scores = self.score_menu(evidence, menu)
        return scores

    def score_menu(self, evidence, menu):
        if self.config.get("rerank_description_head"):
            evidence = description_head(evidence)
        return scores_in_chunks(self.torch, self.tok, self.verifier, evidence, menu, self.catalog,
                                self.config.get("rerank_batch_size"))

    def enrich(self, code, evidence, quantity_evidence=None):
        attrs, fields, issues = [], [], []
        attribute_evidence = evidence[:850]
        measurement_evidence = (quantity_evidence or evidence)[:self.config.get("measurement_evidence_limit", 850)]
        self.tok.padding_side = "left"
        self.verifier.set_adapter("attribute")
        for attr in self.config["attributes"].get(code, []):
            brick, name, allowed = options(self.catalog, {"brick": code, "attribute": attr})
            label = self.choose(attribute_evidence, brick, name, allowed, self.config["attribute_margin"])
            if label == ABSTAIN:
                issues.append({"kind": "missing_evidence", "attribute_code": attr})
            else:
                attrs.append({"attribute_code": attr, "value_code": label,
                              "evidence_excerpt": attribute_evidence})
        candidates = measurement_options(measurement_evidence)
        if candidates and len(candidates) <= 20:
            self.verifier.set_adapter("quantity")
            labels = {key: item["label"] for key, item in candidates.items()}
            for ident, name in MEASUREMENT_NAMES.items():
                label = self.choose(measurement_evidence, "The individual listed trade item", name,
                                    labels, self.config["quantity_margin"])
                if label != ABSTAIN:
                    item = {k: v for k, v in candidates[label].items() if k != "label"}
                    fields.append({"bms_id": ident, "technical_path": FIELDS[ident], **item})
        elif candidates:
            issues.append({"kind": "unresolved_applicability", "reason": "too_many_measurement_spans"})
        return attrs, fields, issues

    def choose(self, evidence, entity, attribute, candidates, min_margin):
        scores = selection(self.torch, self.tok, self.verifier, evidence, entity, attribute, candidates)
        best = scores.topk(2)
        if float(best.values[0] - best.values[1]) < min_margin:
            return ABSTAIN
        return [*candidates, ABSTAIN][int(best.indices[0])]


def result(engine, row, args):
    location = {"source": row["source"], "ordinal": row.get("ordinal")}
    if not row.get("product_id"):
        return {"type": "source_diagnostic", "source_locator": location,
                "reason": row.get("input_error", "missing_product_id")}
    evidence = ProductText.clean(" | ".join(dict.fromkeys(filter(None, row["evidence"].values()))))
    fields, issues = basic_fields(row)
    with engine.torch.inference_mode():
        code = engine.classify(evidence, engine.config["depth"]) if evidence else ABSTAIN
        attrs = []
        if evidence and engine.with_enrichment:
            quantity_evidence = None
            if engine.config.get("xml_property_units") and row.get("quantity_evidence"):
                quantity_evidence = ProductText.clean(row["quantity_evidence"])
            attrs, enriched, extra_issues = engine.enrich(code, evidence, quantity_evidence)
            fields.extend(enriched)
            issues.extend(extra_issues)
    if code == ABSTAIN:
        issues.append({"kind": "classification_abstained", "reason": "insufficient_brick_support"})
    validation = "not_evaluated"
    rule_results = []
    if args.target_market:
        validation = "incomplete"
        measured = {f["bms_id"]: f for f in fields if f["bms_id"] in MEASUREMENT_NAMES}
        rule = check_mass_pair(measured.get("3733"), measured.get("3777"),
                               args.target_market, args.same_packaging)
        if rule:
            rule_results.append(rule)
            if rule["status"] == "failed":
                validation = "failed"
                issues.append({"kind": "invalid_value", "rule_id": rule["rule_id"],
                               "reason": "gross_weight_below_mass_net_content"})
    if engine.profile:
        fields.append({"bms_id": "112", "technical_path": engine.config["market_path"],
                       "value": args.target_market, "evidence_excerpt": "Caller-declared target market"})
        if code != ABSTAIN:
            fields.append({"bms_id": engine.config["gpc_bms_id"], "technical_path": engine.config["gpc_path"],
                           "value": code, "evidence_excerpt": evidence[:850]})
        issues.extend(check_draft(engine.profile, fields, code, engine.catalog.get(code)))
        if any(issue["kind"] == "invalid_value" for issue in issues):
            validation = "failed"
        issues.append({"kind": "unresolved_applicability", "reason": "full_recipient_rules_pending"})
    else:
        issues.append({"kind": "unresolved_applicability", "reason": "recipient_profile_unverified"})
    for field in fields:
        field["source_locator"] = location
    outcome = {"type": "trade_item", "product_id": row["product_id"], "source_locator": location,
               "supplier_id": row.get("supplier_id"), "gtin": row.get("gtin") or None,
               "gpc_release": RELEASE, "gdm_release": GDM_VERSION,
               "status": "abstained" if code == ABSTAIN else "classified",
               "brick_code": None if code == ABSTAIN else code, "brick_attributes": attrs,
               "trade_item_fields": fields, "issues": issues, "requirements_profile": args.requirements_profile,
               "trade_item_validation_status": validation, "rule_results": rule_results}
    if code != ABSTAIN:
        outcome["brick_evidence"] = evidence[:850]
    if args.target_market:
        outcome["target_market"] = args.target_market
        outcome["gdsn_rules_release"] = GDSN_RULES_VERSION
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("--gpc-release", default=RELEASE, choices=[RELEASE])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--draft-enrichment", action="store_true",
                        help="Include experimental learned GPC attribute and measurement fields")
    parser.add_argument("--requirements-profile", choices=[PROFILE])
    parser.add_argument("--target-market", help="Three-digit ISO numeric country code for the partial rule preview")
    parser.add_argument("--same-packaging", action="store_true",
                        help="Declare that quantities refer to the same item and packaging level")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.target_market and (len(args.target_market) != 3 or
                               not args.target_market.isascii() or not args.target_market.isdecimal()):
        parser.error("--target-market must be an ISO numeric country code")
    if args.requirements_profile and args.target_market not in {"056", "442", "528"}:
        parser.error("The Benelux DIY preview requires target market 056, 442, or 528")
    if args.same_packaging and not args.target_market:
        parser.error("--same-packaging requires --target-market")
    config = json.loads((TASK / "deliverables/agenttrained/manifest.json").read_text())
    try:
        records = iter(source_rows(args.input_file))
        first = next(records, None)
        if first is None:
            raise ValueError("No identifiable records in source")
        from itertools import chain

        engine = Engine(config, args.draft_enrichment, args.requirements_profile, args.device)
        for row in islice(chain([first], records), args.limit):
            print(json.dumps(result(engine, row, args), allow_nan=False))
    except (BadZipFile, DefusedXmlException, DelimitedError, OSError, ValueError, SyntaxError) as error:
        print(json.dumps({"type": "source_diagnostic", "source_locator": {"source": args.input_file.name},
                          "reason": f"{type(error).__name__}: {error}"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
