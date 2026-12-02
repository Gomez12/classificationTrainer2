"""Classify product exports and extract supported ETIM feature values as JSONL."""

import argparse
from contextlib import closing, nullcontext
from io import BufferedReader
from itertools import islice
from math import isfinite, log1p
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile
from xml.etree.ElementTree import ParseError
from defusedxml.common import DefusedXmlException

import torch

from .class_names import localized_catalogs, read_class_names
from .decisions import (CLASS_LIMIT, FEATURE_LIMIT, MAX_CLASS_LIMIT, ClassSearch, MultiViewClassSearch, class_prompt, compact,
                        feature_options, feature_prompt, label)
from .dense import HybridSearch
from .model import ChoiceModel, verify_model_files
from .sources import (archive_members, datanorm_records, delimited_records, load_catalogs,
                      pdf_records, spreadsheet_records, xml_rows)

MAX_ARCHIVE_MEMBER = 16 * 1024**3


def source_records(path):
    name = path.name
    suffix = path.suffix.lower()
    if suffix in {".xml", ".txt", ".csv"}:
        with path.open("rb") as stream:
            if suffix == ".xml":
                yield from xml_rows(stream, name, {})
            else:
                yield from delimited_records(stream, name)
    elif suffix == ".zip":
        with ZipFile(path) as bundle:
            members = list(archive_members(bundle))
            if not members:
                raise ValueError("Archive has no supported XML or text files")
            for item in members:
                locator = f"{name}!{item.filename}"
                if item.file_size > MAX_ARCHIVE_MEMBER:
                    yield {"source": locator, "ordinal": None, "product_id": None,
                           "input_error": "archive_member_limit"}
                    continue
                try:
                    with bundle.open(item) as member, BufferedReader(member) as stream:
                        if Path(item.filename).suffix.lower() == ".xml":
                            yield from xml_rows(stream, locator, {})
                        else:
                            yield from delimited_records(stream, locator)
                except (ValueError, OSError, BadZipFile, ParseError, DefusedXmlException) as error:
                    yield {"source": locator, "ordinal": None, "product_id": None, "input_error": str(error)}
    elif suffix in {".xlsx", ".xls"}:
        yield from spreadsheet_records(path)
    elif suffix == ".001":
        yield from datanorm_records(path)
    elif suffix == ".pdf":
        yield from pdf_records(path)
    else:
        raise ValueError(f"Unsupported product export format: {suffix or '(none)'}")


def error_result(row, version, reason, status="error"):
    return {"product_id": row.get("product_id"), "supplier_id": row.get("supplier_id"),
            "source_locator": {"source": row["source"], "record": row.get("ordinal")},
            "etim_version": version, "status": status, "reason": reason,
            "class_id": None, "features": []}


def score_decisions(model, prompts, batch_size=12):
    for offset in range(0, len(prompts), batch_size):
        batch = prompts[offset:offset + batch_size]
        with torch.inference_mode():
            scores = model.logits([model.encode(prompt) for prompt, _ in batch],
                                  [count for _, count in batch])
            yield scores


def choose_scores(scores, unknown_bias=0, rank_prior=0):
    scores = scores.clone()
    scores[:, -1] += unknown_bias
    if rank_prior:
        ranks = torch.arange(1, scores.shape[1], device=scores.device, dtype=scores.dtype)
        scores[:, :-1] -= rank_prior * ranks.log()
    top = scores.topk(2, dim=1)
    return zip(scores.argmax(dim=1).tolist(), (top.values[:, 0] - top.values[:, 1]).tolist())


def choice(model, prompts, batch_size=12, unknown_bias=0, rank_prior=0):
    for scores in score_decisions(model, prompts, batch_size):
        yield from choose_scores(scores, unknown_bias, rank_prior)


def compact_class_scores(model, cases, chunk_size=32, batch_size=16):
    """Score each class against the no-fit response in an interleaved compact menu."""
    prompts, owner, by_case = [], [], []
    for catalog, release, evidence, locale, menu in cases:
        position = len(by_case)
        by_case.append({})
        chunks = (len(menu) + chunk_size - 1) // chunk_size
        for index in range(chunks):
            options = menu[index::chunks]
            prompt = class_prompt(catalog, release, evidence, options, locale)
            prompts.append((prompt, len(options)))
            owner.append((position, options))
    if not prompts:
        return by_case
    logits = torch.cat(list(score_decisions(model, prompts, batch_size=batch_size))).cpu()
    for (position, options), scores in zip(owner, logits, strict=True):
        by_case[position].update(zip(options, (scores[:len(options)] - scores[-1]).tolist(), strict=True))
    return by_case


def blend_ranked_classes(menu, scores, prefix, width, prior, *, tail_only=False, anchor=None, in_order=True):
    """Combine the original leading classes with high-scoring alternatives."""
    positions = {code: index for index, code in enumerate(menu)}
    eligible = menu[CLASS_LIMIT:] if tail_only else menu
    ranked = sorted(eligible, key=lambda code: -(scores[code] - prior * log1p(positions[code])))
    selected = [*menu[:prefix], *ranked]
    if anchor:
        selected.insert(0, anchor)
    choices = list(dict.fromkeys(selected))[:width]
    return sorted(choices, key=positions.__getitem__) if in_order else choices


def verified_class(model, catalog, version, evidence, locale, shortlist, finalists, margin, settings):
    from .class_verification import blend_prior, proposal_confidence, select_blend, verifier_menu, verify_prompt

    menu = verifier_menu(finalists, shortlist, max(settings["width"], len(finalists)))
    baseline_prompt = class_prompt(catalog, version, evidence, finalists, locale)
    baseline, = score_decisions(model, [(baseline_prompt, len(finalists))])
    proposals = [(verify_prompt(catalog, version, evidence, code, locale), 2) for code in menu]
    with model.use_adapter(settings.get("name", "verifier")):
        logits = torch.cat(list(score_decisions(model, proposals, batch_size=settings["batch_size"]))).cpu()
    confidence = dict(zip(menu, proposal_confidence(logits), strict=True))
    prior = blend_prior(finalists, confidence)
    return select_blend(finalists, baseline[0].cpu(), prior, margin, settings["weight"])


def infer_row(row, version, versions, search, model, class_margin, feature_margin,
              search_mode="original", class_unknown_bias=0, class_rank_prior=0, precomputed_terms=None, use_feature_adapter=False, feature_scores=None, catalog_options=None,
              class_catalog=None, rerank_prefix=None, rerank_prior=.35, expanded_numeric=False, rerank_locale=None,
              class_roles=None, class_verifier=None, feature_evidence=None, feature_witness=None,
              native_pdf_roles=None, epbd_fields=False, epbd_verifier=None, epbd_hrv=None):
    if not row.get("product_id"):
        return error_result(row, version, row.get("input_error", "missing_product_id"))
    if version not in versions:
        return error_result(row, version, "unsupported_etim_release")
    locale, evidence = max(row["evidence"].items(), key=lambda item: len(item[1]), default=("en", ""))
    evidence = evidence[:720]
    if not compact(evidence):
        return error_result(row, version, "missing_product_evidence", status="abstained")
    fields = evidence
    if epbd_fields:
        from .epbd import feature_text

        fields = feature_text(row, locale, evidence)
    catalog = versions[version]
    anchored = None
    source_logicals = None
    if epbd_hrv:
        from .hrv import combine_role, declared_features, eligible_pair, rank_pair

        if codes := eligible_pair(row, locale, evidence, catalog):
            code, margin = rank_pair(model, catalog, version, evidence, locale, codes,
                                     epbd_hrv["adapter"], epbd_hrv.get("prompt", "catalog"))
            code, margin = combine_role(evidence, code, margin, epbd_hrv.get("profile"))
            if margin >= epbd_hrv["margin"]:
                anchored = code
                source_logicals = declared_features(evidence, locale, epbd_hrv)
    if native_pdf_roles and not anchored:
        from .class_roles import catalog_native_role, native_pdf_source

        if native_rules := native_pdf_roles.get(native_pdf_source(row)):
            anchored = catalog_native_role(evidence, catalog, native_rules)
    if class_roles and not anchored:
        from .class_roles import title_anchor

        anchored = title_anchor(locale, evidence, catalog["Class"], class_roles, secondary=True)
    if anchored:
        return extract_features(row, version, catalog, model, anchored, locale, fields, feature_margin,
                                use_feature_adapter=use_feature_adapter, feature_scores=feature_scores,
                                expanded_numeric=expanded_numeric, feature_evidence=feature_evidence,
                                feature_witness=feature_witness, source_logicals=source_logicals)
    if catalog_options is not None:
        options = catalog_options
    elif search_mode in {"normalized", "dense_fusion"}:
        terms = model.search_terms([evidence])[0] if precomputed_terms is None else precomputed_terms
        options = search.lookup(version, evidence, terms)
    else:
        options = search.lookup(version, evidence)
    if not options:
        return error_result(row, version, "no_class_candidates", status="abstained")
    shortlist = options
    if rerank_prefix is not None and len(options) > CLASS_LIMIT:
        if rerank_locale is None or locale.lower().split("-")[0] == rerank_locale:
            with model.use_adapter("reranker"):
                scores, = compact_class_scores(model, [(catalog, version, evidence, locale, options)],
                                               batch_size=getattr(model, "class_rank_batch_size", 8))
            options = blend_ranked_classes(options, scores, rerank_prefix, CLASS_LIMIT, rerank_prior)
        else:
            options = options[:CLASS_LIMIT]
    prompt_locale = locale.lower().split("-")[0] if class_catalog is not None else locale
    decision_catalog = class_catalog if class_catalog is not None else catalog
    if epbd_verifier and class_verifier:
        from .epbd import product_sheet

        if locale in {"fr", "nl"} and product_sheet(row) == "1-1-1":
            class_verifier = {**class_verifier, "name": epbd_verifier}
    if class_verifier and len(options) > 1:
        class_id = verified_class(model, decision_catalog, version, evidence, locale.lower().split("-")[0],
                                  shortlist, options, class_margin, class_verifier)
    else:
        prompt = class_prompt(decision_catalog, version, evidence, options, prompt_locale)
        position, margin = next(choice(model, [(prompt, len(options))], unknown_bias=class_unknown_bias,
                                       rank_prior=class_rank_prior))
        class_id = None if position >= len(options) or margin < class_margin else options[position]
    if class_id is None:
        return error_result(row, version, "uncertain_class", status="abstained")
    return extract_features(row, version, catalog, model, class_id, locale, fields, feature_margin,
                            use_feature_adapter=use_feature_adapter, feature_scores=feature_scores,
                            expanded_numeric=expanded_numeric, feature_evidence=feature_evidence,
                            feature_witness=feature_witness)


def extract_features(row, version, catalog, model, class_id, locale, evidence, feature_margin, *,
                     use_feature_adapter=False, feature_scores=None, expanded_numeric=False,
                     feature_evidence=None, evidence_trace=None, feature_witness=None,
                     eligible_features=None, source_logicals=None):
    """Extract supported values after a class has been selected for this release."""
    cls = catalog["Class"][class_id]
    unresolved = []
    choices = []
    features = []
    witnessed_candidates = {}
    feature_text = evidence
    if feature_evidence:
        from .feature_evidence import axis_values, defined_value, product_evidence

        strict_evidence = feature_evidence.startswith("safe_")
        feature_locale = locale.split("-")[0].lower()
        snippets = list(product_evidence(evidence, strict_evidence))
        dimensions = axis_values(snippets, feature_locale if strict_evidence else None)
        if strict_evidence:
            feature_text = " | ".join(snippets)
    if feature_witness:
        from .feature_evidence import product_evidence
        from .feature_witness import fixed_value, witnessed_values

        witness_spans = list(product_evidence(evidence, strict=True))
    for code, spec in cls["features"].items():
        if eligible_features is not None and code not in eligible_features:
            continue
        entry = catalog["Feature"][code]
        kind = entry["type"]
        if kind == "Logical" and source_logicals and code in source_logicals:
            value = source_logicals[code]
            features.append({"feature_id": code, "value": value})
            if evidence_trace is not None:
                evidence_trace[code] = [value]
            continue
        values = feature_options(catalog, spec, kind, feature_text, locale, expanded_numeric=expanded_numeric)
        # A generic yes/no in a source record does not establish an arbitrary property.
        if kind == "Logical":
            names = set(entry["labels"].values()) - {""}
            explicit = any(re.search(r"(?<!\w)" + re.escape(name) +
                                     r"\s*[:=]\s*(?:yes|no|true|false|ja|nein|nee|oui|non)\b",
                                     feature_text, re.IGNORECASE) for name in names)
            if not explicit:
                values = []
        if feature_evidence:
            explicit_options = defined_value(catalog, code, spec, feature_locale, snippets, dimensions, strict_evidence)
            if len(explicit_options) == 1 and feature_evidence in {"direct", "safe_direct"}:
                feature = {"feature_id": code, "value": explicit_options[0][0]}
                if spec["unit"]:
                    feature["unit_id"] = spec["unit"]
                features.append(feature)
                if evidence_trace is not None:
                    evidence_trace[code] = [explicit_options[0][0]]
                continue
            values = (explicit_options + [item for item in values
                                         if not any(item[0] == option[0] for option in explicit_options)])[:FEATURE_LIMIT]
        if evidence_trace is not None:
            evidence_trace[code] = [value for value, _ in values]
        if values:
            if feature_witness:
                supported = witnessed_values(catalog, cls, code, witness_spans, [value for value, _ in values])
                if supported:
                    witnessed_candidates[code] = supported
            prompt = feature_prompt(catalog, version, feature_text, class_id, code, values, locale)
            choices.append((code, spec, values, prompt))
        else:
            unresolved.append({"feature_id": code, "reason": "no_candidate_in_evidence"})
    context = model.feature_adapter() if use_feature_adapter and choices else nullcontext()
    with context:
        picked = choice(model, [(prompt, len(values)) for _, _, values, prompt in choices],
                        batch_size=getattr(model, "feature_batch_size", 12))
        for (code, spec, values, _), (position, margin) in zip(choices, picked, strict=True):
            if position >= len(values) or margin < feature_margin:
                unresolved.append({"feature_id": code, "reason": "uncertain_value"})
                continue
            feature = {"feature_id": code, "value": values[position][0]}
            if spec["unit"]:
                feature["unit_id"] = spec["unit"]
            features.append(feature)
            if feature_scores is not None:
                feature_scores[code] = margin
    unseen = witnessed_candidates.keys() & {field["feature_id"] for field in unresolved}
    if unseen:
        with model.use_adapter(feature_witness["name"]):
            proposed = extract_features(row, version, catalog, model, class_id, locale, evidence,
                                        feature_witness["margin"], expanded_numeric=expanded_numeric,
                                        feature_evidence=feature_evidence, eligible_features=unseen)
        supported = [item for item in proposed["features"]
                     if fixed_value(item["value"]) in witnessed_candidates[item["feature_id"]]]
        if supported:
            new_codes = {item["feature_id"] for item in supported}
            features.extend(supported)
            unresolved = [item for item in unresolved if item["feature_id"] not in new_codes]
    return {"product_id": row["product_id"], "supplier_id": row.get("supplier_id"),
            "source_locator": {"source": row["source"], "record": row["ordinal"]},
            "etim_version": version, "status": "classified", "class_id": class_id,
            "class_label": label(cls, locale), "features": features, "unresolved_features": unresolved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--etim-version", required=True)
    parser.add_argument("--catalog", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-reference", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--dense-adapter", type=Path)
    parser.add_argument("--dense-index-directory", type=Path)
    parser.add_argument("--candidate-manifest")
    parser.add_argument("--feature-adapter", type=Path)
    parser.add_argument("--feature-witness", type=Path)
    parser.add_argument("--feature-witness-margin", type=float, default=5)
    parser.add_argument("--german-class-names", type=Path)
    parser.add_argument("--class-roles", type=Path)
    parser.add_argument("--native-pdf-roles", type=Path)
    parser.add_argument("--class-verifier", type=Path)
    parser.add_argument("--epbd-verifier", type=Path)
    parser.add_argument("--epbd-hrv-verifier", type=Path)
    parser.add_argument("--epbd-hrv-margin", type=float, default=0)
    parser.add_argument("--epbd-hrv-prompt", choices=("catalog", "application"), default="catalog")
    parser.add_argument("--epbd-hrv-bypass-feature", action="store_true")
    parser.add_argument("--epbd-hrv-legacy-motor-feature", action="store_true")
    parser.add_argument("--epbd-hrv-profile", type=json.loads)
    parser.add_argument("--verifier-width", type=int, default=80)
    parser.add_argument("--verifier-weight", type=float, default=2)
    parser.add_argument("--rerank-adapter", type=Path)
    parser.add_argument("--rerank-prefix", type=int, default=32)
    parser.add_argument("--rerank-prior", type=float, default=.35)
    parser.add_argument("--rerank-locale", choices=("de", "en", "fr", "nl"))
    parser.add_argument("--retrieval-examples", type=Path)
    parser.add_argument("--search", choices=("original", "multiview", "normalized", "dense_fusion"), default="original")
    parser.add_argument("--class-limit", type=int, default=CLASS_LIMIT,
                        help=f"Dense fusion candidate count, up to {MAX_CLASS_LIMIT}")
    parser.add_argument("--class-margin", type=float, default=0)
    parser.add_argument("--class-unknown-bias", type=float, default=0)
    parser.add_argument("--class-rank-prior", type=float, default=0)
    parser.add_argument("--feature-margin", type=float, default=0)
    parser.add_argument("--expanded-numeric", action="store_true")
    parser.add_argument("--feature-evidence", choices=("candidates", "direct", "safe_candidates", "safe_direct"))
    parser.add_argument("--epbd-fields", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.class_limit <= MAX_CLASS_LIMIT:
        parser.error(f"--class-limit must be between 1 and {MAX_CLASS_LIMIT}")
    if args.class_limit != CLASS_LIMIT and args.search != "dense_fusion":
        parser.error("--class-limit requires --search dense_fusion")
    if args.rerank_adapter and (args.class_limit <= CLASS_LIMIT or not 0 <= args.rerank_prefix <= CLASS_LIMIT):
        parser.error("Reranking requires a wide class limit and a valid original-prefix size")
    if args.class_verifier:
        if not 1 <= args.verifier_width <= MAX_CLASS_LIMIT or not isfinite(args.verifier_weight):
            parser.error("Class verification requires a valid width and finite weight")
        if args.class_unknown_bias or args.class_rank_prior:
            parser.error("Class verification requires neutral baseline bias and rank prior")
    if args.feature_witness and not isfinite(args.feature_witness_margin):
        parser.error("Feature witness margin must be finite")
    if args.epbd_hrv_verifier and (not isfinite(args.epbd_hrv_margin) or args.epbd_hrv_margin < 0):
        parser.error("EPBD heat-recovery margin must be finite and non-negative")
    if (profile := args.epbd_hrv_profile) is not None:
        if (not isinstance(profile, dict) or set(profile) != {"weights", "semantic_weight"}
                or not isinstance(profile["weights"], list) or len(profile["weights"]) != 4
                or not all(type(value) in (int, float) and isfinite(value)
                           for value in [*profile["weights"], profile["semantic_weight"]])
                or profile["semantic_weight"] < 0):
            parser.error("EPBD heat-recovery profile requires four finite weights and a non-negative semantic weight")
    versions = load_catalogs(args.catalog)
    roles = None
    if args.class_roles:
        from .class_roles import load_class_roles

        roles = load_class_roles(args.class_roles, versions)
    native_roles = None
    if args.native_pdf_roles:
        from .class_roles import load_native_roles

        native_roles = load_native_roles(args.native_pdf_roles, versions)
    localized = localized_catalogs(versions, read_class_names(args.german_class_names)) if args.german_class_names else {}
    if args.etim_version in versions:
        rows = []
        if args.retrieval_examples:
            with args.retrieval_examples.open() as stream:
                rows = [json.loads(line) for line in stream]
        verify_model_files(args.model, json.loads(args.model_reference.read_text())["models"][0]["files"])
        model = ChoiceModel(args.model, args.adapter)
        if args.feature_adapter:
            model.load_feature_adapter(args.feature_adapter)
        if args.feature_witness:
            model.load_inference_adapter(args.feature_witness, "feature_witness")
        if args.rerank_adapter:
            model.load_inference_adapter(args.rerank_adapter, "reranker")
        if args.class_verifier:
            model.load_inference_adapter(args.class_verifier, "verifier")
        if args.epbd_verifier:
            model.load_inference_adapter(args.epbd_verifier, "epbd_verifier")
        if args.epbd_hrv_verifier:
            model.load_inference_adapter(args.epbd_hrv_verifier, "hrv_verifier")
        verifier = ({"width": args.verifier_width, "weight": args.verifier_weight, "batch_size": 4}
                    if args.class_verifier else None)
        active = {args.etim_version: versions[args.etim_version]}
        if args.search == "dense_fusion":
            if not args.dense_adapter:
                parser.error("Dense fusion requires --dense-adapter")
            dense_model, dense_adapter = model, "retrieval"
            if args.adapter:
                model.load_inference_adapter(args.dense_adapter, dense_adapter)
            else:
                dense_model, dense_adapter = ChoiceModel(args.model, args.dense_adapter), None
            vectors = None
            if args.dense_index_directory:
                from safetensors import safe_open

                release = args.etim_version
                index = args.dense_index_directory / f"{release}.safetensors"
                with safe_open(index, framework="pt", device="cpu") as stored:
                    expected = {"candidate_manifest": args.candidate_manifest, "etim_release": release,
                                "index_format": "1"}
                    if stored.metadata() != expected:
                        parser.error(f"Search index does not match the installed ETIM {release} candidate.")
                    vectors = {release: stored.get_tensor("vectors")}
            search = HybridSearch(active, dense_model, class_limit=args.class_limit, adapter=dense_adapter,
                                  stored_vectors=vectors)
        elif args.search == "original":
            search = ClassSearch(active, rows)
        else:
            search = MultiViewClassSearch(active)
    else:
        model = search = None
        verifier = None
    witness = ({"name": "feature_witness", "margin": args.feature_witness_margin} if args.feature_witness else None)
    epbd_hrv = ({"adapter": "hrv_verifier", "margin": args.epbd_hrv_margin,
                 "prompt": args.epbd_hrv_prompt, "bypass_feature": args.epbd_hrv_bypass_feature,
                 "legacy_motor_feature": args.epbd_hrv_legacy_motor_feature,
                 "profile": args.epbd_hrv_profile}
                if args.epbd_hrv_verifier else None)
    try:
        source = source_records(args.input)
        with closing(source):
            seen = False
            for row in islice(source, args.limit):
                seen = True
                print(json.dumps(infer_row(row, args.etim_version, versions, search, model,
                                           args.class_margin, args.feature_margin, args.search,
                                           args.class_unknown_bias, args.class_rank_prior,
                                           use_feature_adapter=bool(args.feature_adapter),
                                           class_catalog=localized.get(args.etim_version),
                                           rerank_prefix=args.rerank_prefix if args.rerank_adapter else None,
                                           rerank_prior=args.rerank_prior, expanded_numeric=args.expanded_numeric,
                                           rerank_locale=args.rerank_locale, class_roles=roles,
                                           class_verifier=verifier, feature_evidence=args.feature_evidence,
                                           feature_witness=witness, native_pdf_roles=native_roles,
                                           epbd_fields=args.epbd_fields,
                                           epbd_verifier="epbd_verifier" if args.epbd_verifier else None,
                                           epbd_hrv=epbd_hrv),
                                 ensure_ascii=True))
            if not seen and args.limit != 0:
                raise ValueError("No products found in source")
    except (ValueError, OSError, BadZipFile, ParseError, DefusedXmlException) as error:
        print(json.dumps(error_result({"source": args.input.name}, args.etim_version, str(error))))
        return 1
    return 0



if __name__ == "__main__":
    sys.exit(main())
