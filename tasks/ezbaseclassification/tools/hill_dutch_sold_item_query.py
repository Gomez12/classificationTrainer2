"""Evaluate catalog-independent Dutch descriptions as a supplemental retrieval view."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import balanced_panel
from hill_model import assert_inputs, bounded_stop, load_components
from hill_multiview_menus import ranked_union, record_measure
from hill_native_retrieval import merge_menu
from hill_prioritize_sold_fields import prioritize
from hill_semantic_query import search_phrase
from teacher import FOLDER, PROGRESS, RELEASE, update_current


DIGITS = re.compile(r"\d+")


def sanitized(text, evidence):
    phrase = search_phrase(text)
    if phrase is None:
        return None, "unusable response"
    if set(DIGITS.findall(phrase)) - set(DIGITS.findall(evidence)):
        return None, "unguarded number"
    return phrase, "valid phrase"


def rewrite_batch(model, sources, instruction, max_tokens):
    tokenizer = model.tokenizer
    pad = tokenizer.pad_token_id
    if pad is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    batches = []
    for evidence in sources:
        article = json.dumps({"article": evidence}, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        batches.append([{"role": "system", "content": instruction}, {"role": "user", "content": article}])
    tokens = tokenizer.apply_chat_template(batches, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                                           return_dict=True, return_tensors="pt", padding=True).to(model.device)
    width = tokens["input_ids"].size(1)
    with model.torch.inference_mode():
        output = model.model.generate(**tokens, max_new_tokens=max_tokens, do_sample=False, use_cache=True,
                                      pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)


def retrieved(row, original, phrase, lexical, product_fields):
    if phrase is None:
        return {"fused_eight": original, "dutch_append": original, "dutch_and_article_append": original,
                "dutch_reserved": original}, []
    generated = [leaf for leaf, _ in lexical.retrieve(phrase, 72, "nl-NL")]
    title, description, traits = product_fields(row["evidence"])
    primary = ". ".join(part for part in (title, description[:150], traits[:95]) if part)
    grounded = [leaf for leaf, _ in lexical.retrieve(primary, 72, row["language"])]
    scores = ranked_union(((1, generated), (0.8, grounded)))
    extra = [leaf for leaf in generated if leaf not in original]
    agreement = [leaf for leaf in scores if leaf in generated and leaf in grounded and leaf not in original]
    return {"fused_eight": original, "dutch_append": merge_menu(original, extra[:2], width=10),
            "dutch_and_article_append": merge_menu(original, agreement[:2], width=10),
            "dutch_reserved": merge_menu(original[:7], extra[:1], original)}, generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=45)
    source = list(normalized_rows(config["panel"]))
    index = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(config["menus"])}
    if len(source) != len(index) or {row["id"] for row in source} != index.keys():
        raise ValueError("The registered native corpus and comparison menus differ")
    cases = balanced_panel(source, config["seed"], config["target_records"])[config.get("start_at", 0):]
    update_current(phase=f"Loading the pinned base model to infer Dutch product phrases for {len(cases):,} cases")
    _, _, model = load_components(progress)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import TITLE_FIELDS, normalized_name
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    valid = set(catalog.leaves)
    lexical = ProductSearch(catalog)
    instructions = (ROOT / config["instructions"]).read_text()
    status, diagnostic = Counter(), Counter()
    metrics = defaultdict(lambda: defaultdict(Counter))
    examples, hits = defaultdict(list), defaultdict(set)
    row_count = 0
    last = started
    title_fields = {field.casefold() for field in TITLE_FIELDS}

    def results():
        nonlocal row_count, last
        width = config["batch_width"]
        for offset in range(0, len(cases), width):
            if monotonic() >= stop:
                break
            batch = cases[offset:offset + width]
            snippets = [prioritize(row["evidence"], title_fields, normalized_name)[:config["evidence_limit"]] for row in batch]
            decoded = rewrite_batch(model, snippets, instructions, config["max_new_tokens"])
            for row, text in zip(batch, decoded, strict=True):
                phrase, classification = sanitized(text, row["evidence"])
                status[classification] += 1
                base = [leaf for leaf in index[row["id"]] if leaf in valid]
                choices, raw = retrieved(row, base, phrase, lexical, product_fields)
                expected = row["expected"]
                if expected and expected not in valid:
                    raise ValueError("The expected supplier leaf does not exist in the current snapshot")
                group = expected.rsplit("/", 1)[0] if expected else None
                for arm, menu in choices.items():
                    if not set(menu) <= valid or len(menu) != len(set(menu)):
                        raise ValueError("A candidate set includes an unknown or duplicate leaf")
                    for span in ("all", f"language::{row['language']}", f"format::{row['format']}"):
                        record_measure(metrics[span][arm], menu, base, expected)
                    if expected and expected in menu:
                        hits[arm].add(expected)
                if expected and expected not in base:
                    in_raw = expected in raw
                    change = expected in choices["dutch_append"] or expected in choices["dutch_and_article_append"]
                    diagnostic.update({"original misses": 1, "same family in original": any(
                        path.rsplit("/", 1)[0] == group for path in base), "exact in generated retrieval": in_raw,
                        "expected family in generated retrieval": any(path.rsplit("/", 1)[0] == group for path in raw)})
                    bucket = "rescued" if change else "found deeper" if in_raw else "unresolved"
                    if len(examples[bucket]) < 18:
                        examples[bucket].append({"id": row["id"], "expected": expected, "caption": catalog.nodes[expected]["nl-NL"],
                                                 "evidence": row["evidence"][:450], "query": phrase,
                                                 "raw_reply": text[:150], "reason": classification,
                                                 "rank": raw.index(expected) + 1 if in_raw else None})
                row_count += 1
                if monotonic() - last > 28:
                    last = monotonic()
                    update_current(phase=f"Tested Dutch product phrases on {row_count:,} matched supplier products",
                                   hill_metrics={"paired products": row_count, "accepted phrases": status["valid phrase"]},
                                   device=model.device)
                yield {"id": row["id"], "group": row["group"], "expected": expected, "query": phrase,
                       "query_result": classification, "menus": choices}

    artifact = persist(FOLDER / f"{config['id']}-menus.jsonl.gz", results())
    if not row_count:
        raise RuntimeError("No bounded proof cases were scored")
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "ranges": [config.get("start_at", 0), config.get("start_at", 0) + row_count],
              "records": row_count, "planned": len(cases), "query_results": status, "candidate_metrics": metrics,
              "distinct_exact_offered": {arm: len(paths) for arm, paths in hits.items()}, "diagnostic": diagnostic,
              "examples": examples, "menus": artifact, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Compared Dutch catalog phrase recall on {row_count:,} supplier articles",
                   hill_metrics=report["distinct_exact_offered"],
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
