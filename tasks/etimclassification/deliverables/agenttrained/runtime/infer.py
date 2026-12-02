"""Classify product exports and extract supported ETIM feature values as JSONL."""

import argparse
from contextlib import closing, nullcontext
from io import BufferedReader
from itertools import islice
from math import log1p
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile
from xml.etree.ElementTree import ParseError
from defusedxml.common import DefusedXmlException

import torch

from .class_names import localized_catalogs, read_class_names
from .decisions import (CLASS_LIMIT, MAX_CLASS_LIMIT, ClassSearch, MultiViewClassSearch, class_prompt, compact,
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


def infer_row(row, version, versions, search, model, class_margin, feature_margin,
              search_mode="original", class_unknown_bias=0, class_rank_prior=0, precomputed_terms=None, use_feature_adapter=False, feature_scores=None, catalog_options=None,
              class_catalog=None, rerank_prefix=None, rerank_prior=.35, expanded_numeric=False, rerank_locale=None):
    if not row.get("product_id"):
        return error_result(row, version, row.get("input_error", "missing_product_id"))
    if version not in versions:
        return error_result(row, version, "unsupported_etim_release")
    locale, evidence = max(row["evidence"].items(), key=lambda item: len(item[1]), default=("en", ""))
    evidence = evidence[:720]
    if not compact(evidence):
        return error_result(row, version, "missing_product_evidence", status="abstained")
    catalog = versions[version]
    if catalog_options is not None:
        options = catalog_options
    elif search_mode in {"normalized", "dense_fusion"}:
        terms = model.search_terms([evidence])[0] if precomputed_terms is None else precomputed_terms
        options = search.lookup(version, evidence, terms)
    else:
        options = search.lookup(version, evidence)
    if not options:
        return error_result(row, version, "no_class_candidates", status="abstained")
    if rerank_prefix is not None and len(options) > CLASS_LIMIT:
        if rerank_locale is None or locale.lower().split("-")[0] == rerank_locale:
            with model.use_adapter("reranker"):
                scores, = compact_class_scores(model, [(catalog, version, evidence, locale, options)],
                                               batch_size=getattr(model, "class_rank_batch_size", 8))
            options = blend_ranked_classes(options, scores, rerank_prefix, CLASS_LIMIT, rerank_prior)
        else:
            options = options[:CLASS_LIMIT]
    prompt_locale = locale.lower().split("-")[0] if class_catalog is not None else locale
    prompt = class_prompt(class_catalog if class_catalog is not None else catalog, version, evidence, options,
                          prompt_locale)
    position, margin = next(choice(model, [(prompt, len(options))], unknown_bias=class_unknown_bias,
                                   rank_prior=class_rank_prior))
    if position >= len(options) or margin < class_margin:
        return error_result(row, version, "uncertain_class", status="abstained")
    return extract_features(row, version, catalog, model, options[position], locale, evidence, feature_margin,
                            use_feature_adapter=use_feature_adapter, feature_scores=feature_scores,
                            expanded_numeric=expanded_numeric)


def extract_features(row, version, catalog, model, class_id, locale, evidence, feature_margin, *,
                     use_feature_adapter=False, feature_scores=None, expanded_numeric=False):
    """Extract supported values after a class has been selected for this release."""
    cls = catalog["Class"][class_id]
    unresolved = []
    choices = []
    for code, spec in cls["features"].items():
        entry = catalog["Feature"][code]
        kind = entry["type"]
        values = feature_options(catalog, spec, kind, evidence, locale, expanded_numeric=expanded_numeric)
        # A generic yes/no in a source record does not establish an arbitrary property.
        if kind == "Logical":
            names = set(entry["labels"].values()) - {""}
            explicit = any(re.search(r"(?<!\w)" + re.escape(name) +
                                     r"\s*[:=]\s*(?:yes|no|true|false|ja|nein|nee|oui|non)\b",
                                     evidence, re.IGNORECASE) for name in names)
            if not explicit:
                values = []
        if values:
            prompt = feature_prompt(catalog, version, evidence, class_id, code, values, locale)
            choices.append((code, spec, values, prompt))
        else:
            unresolved.append({"feature_id": code, "reason": "no_candidate_in_evidence"})
    features = []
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
    parser.add_argument("--feature-adapter", type=Path)
    parser.add_argument("--german-class-names", type=Path)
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
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.class_limit <= MAX_CLASS_LIMIT:
        parser.error(f"--class-limit must be between 1 and {MAX_CLASS_LIMIT}")
    if args.class_limit != CLASS_LIMIT and args.search != "dense_fusion":
        parser.error("--class-limit requires --search dense_fusion")
    if args.rerank_adapter and (args.class_limit <= CLASS_LIMIT or not 0 <= args.rerank_prefix <= CLASS_LIMIT):
        parser.error("Reranking requires a wide class limit and a valid original-prefix size")
    versions = load_catalogs(args.catalog)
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
        if args.rerank_adapter:
            model.load_inference_adapter(args.rerank_adapter, "reranker")
        active = {args.etim_version: versions[args.etim_version]}
        if args.search == "dense_fusion":
            if not args.dense_adapter:
                parser.error("Dense fusion requires --dense-adapter")
            search = HybridSearch(active, ChoiceModel(args.model, args.dense_adapter), class_limit=args.class_limit)
        elif args.search == "original":
            search = ClassSearch(active, rows)
        else:
            search = MultiViewClassSearch(active)
    else:
        model = search = None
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
                                           rerank_locale=args.rerank_locale),
                                 ensure_ascii=True))
            if not seen and args.limit != 0:
                raise ValueError("No products found in source")
    except (ValueError, OSError, BadZipFile, ParseError, DefusedXmlException) as error:
        print(json.dumps(error_result({"source": args.input.name}, args.etim_version, str(error))))
        return 1
    return 0



if __name__ == "__main__":
    sys.exit(main())
