"""Train and assess position-independent ETIM class verification."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import log1p
from random import Random
from time import monotonic

import torch

from deliverables.WebTest.server import Engine
from runtime.class_verification import blend_prior, proposal_confidence, select_blend, verifier_menu, verify_prompt
from runtime.decisions import class_prompt, compact, label
from runtime.infer import score_decisions
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, balanced, decision, write_rows
from tools.rank_lexicon import load
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def selection_fold(group, seed):
    value = sha256(f"{seed}:{group}".encode()).digest()
    return "development" if int.from_bytes(value[:4], "big") % 100 < 18 else "train"


def prepare(cfg):
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    displays, _ = load(cfg["lexicon"], catalogs)
    rng = Random(cfg["seed"])
    excluded = {r["group_id"] for spec in cfg["exclude"] for r in checked_rows(spec)}
    fixed = checked_rows(cfg["fixed_validation"]) if cfg.get("fixed_validation") else []
    excluded.update(r["group_id"] for r in fixed)
    groups = {}
    for i, spec in enumerate([cfg["training"], *cfg.get("additional_training", [])]):
        rows = checked_rows(spec)
        rng.shuffle(rows)
        allowed = {"Teacher-labelled DirtyInput product", "IXF realistic listing synthetic"}
        if i:
            allowed.update(("IXF-derived synthetic", "IXF paraphrase synthetic"))
        for row in rows:
            if row["kind"] == "class" and row["source"] in allowed and row["group_id"] not in excluded:
                groups.setdefault(row["group_id"], row)
    families = defaultdict(list)
    for version, tables in catalogs.items():
        for code, entry in tables["Class"].items():
            families[version, entry["group"]].append(code)
    output = defaultdict(list)
    prompts_per_group = cfg.get("negatives", 3)
    for row in groups.values():
        release, expected = row["version"], row["class_id"]
        catalog = displays[release]
        evidence = row.get("evidence") or original_evidence(row)
        if not evidence:
            continue
        nearby = [c for c in row.get("source_menu", row["options"]) if c != expected]
        peers = [c for c in families[release, row["catalog_group"]] if c != expected]
        rng.shuffle(peers)
        codes = list(dict.fromkeys([*nearby[:5], *peers[:8], *nearby[5:20]]))
        exact = compact(label(catalog["Class"][expected], "en"))
        codes = [code for code in codes if compact(label(catalog["Class"][code], "en")) != exact]
        if not codes:
            continue
        ranks = min(prompts_per_group, len(codes))
        competitors = [codes[0], *rng.sample(codes[1:], ranks-1)]
        split = "train" if fixed else selection_fold(row["group_id"], cfg["seed"])
        for code in [expected, *competitors]:
            answer = "fits" if code == expected else "does not fit"
            prompt = verify_prompt(catalog, release, evidence, code, row["locale"].split("-")[0])
            output[split].append(decision({**row, "split": split}, prompt, answer,
                                          ["fits", "does not fit"], "class", answer, proposed_class=code))
    if fixed:
        output["development"] = fixed
    panel = {}
    for split, cases in output.items():
        rng.shuffle(cases)
        name = f'{cfg["id"]}-{split}.jsonl'
        write_rows(name, cases)
        panel[split] = {"path": name, "sha256": checksum(ARTIFACTS / name), "decisions": len(cases),
                        "groups": len({r["group_id"] for r in cases}),
                        "families": len({r["catalog_group"] for r in cases}),
                        "positive": sum(r["target"] == "fits" for r in cases)}
    save_json(ARTIFACTS / (cfg["id"] + ".json"), panel)
    print(panel, flush=True)


def candidate_menu(row, width):
    head = row["menus"]["wide"]
    screened = row["decision_menu"]
    return verifier_menu(screened, head, width)


def scores(engine, rows, width, batch_size=16, rank_odds=False):
    model = engine.model
    for offset in range(0, len(rows), 12):
        batch = rows[offset:offset+12]
        menus = [candidate_menu(row, width) for row in batch]
        prompts = [(verify_prompt(engine.class_catalogs.get(r["version"], engine.catalogs[r["version"]]),
                                  r["version"], r["evidence"], code, r["locale"].split("-")[0]), 2)
                   for r, menu in zip(batch, menus, strict=True) for code in menu]
        with model.use_adapter("verifier"):
            logits = torch.cat(list(score_decisions(model, prompts, batch_size=batch_size))).cpu()
        margins = iter(proposal_confidence(logits, rank_odds))
        for menu in menus:
            yield {code: next(margins) for code in menu}


def released_scores(engine, rows):
    prompts = []
    for r in rows:
        version = r["version"]
        catalog = engine.class_catalogs.get(version, engine.catalogs[version])
        menu = r["decision_menu"]
        prompts.append((class_prompt(catalog, version, r["evidence"], menu, r["locale"].split("-")[0]),
                        len(menu)))
    return torch.cat([batch.cpu() for batch in score_decisions(engine.model, prompts, batch_size=8)])


def score_blends(row, confidence, logits, margin):
    menu = row["decision_menu"]
    prior = blend_prior(menu, confidence)
    return {f"blend_{weight:g}": select_blend(menu, logits, prior, margin, weight)
            for weight in (.5, 1., 2.)}


def evaluate(cfg):
    spec = cfg["development"]
    p = ARTIFACTS / spec["path"]
    if checksum(p) != spec["sha256"]:
        raise ValueError("Class development panel changed")
    for file, expected in cfg["checkpoint_files"].items():
        if checksum(file) != expected:
            raise ValueError("Verifier checkpoint changed")
    engine = Engine("cuda", cfg["candidate"])
    engine.load_model()
    engine.model.load_inference_adapter(cfg["verifier"], "verifier")
    panels = {}
    for name, data in read_json(p)["panels"].items():
        origin = data["arms"]["challenger"]
        rows = origin.get("rows", data.get("rows"))
        outcomes_by_group = dict(zip((r["group_id"] for r in rows), origin["outcomes"], strict=True))
        if cap := cfg.get("panel_caps", {}).get(name):
            rows = balanced(rows, cap, 1, cfg["seed"])
        reference = [outcomes_by_group[r["group_id"]] for r in rows]
        tally, details = Counter(), []
        start = monotonic()
        rank_odds = cfg.get("rank_odds", False)
        baseline_scores = released_scores(engine, rows) if cfg.get("blend_released_logits") else [None] * len(rows)
        proposed = scores(engine, rows, cfg["width"], cfg.get("batch_size", 16), rank_odds)
        for row, incumbent, raw_base, confidence in zip(rows, reference, baseline_scores, proposed, strict=True):
            expected, before = row["class_id"], incumbent["class_id"]
            wide_rank = {code: i for i, code in enumerate(row["menus"]["wide"])}
            selected = max(confidence, key=confidence.get)
            weighted = max(confidence, key=lambda code: confidence[code] - .7 * log1p(wide_rank[code]))
            if weighted != before:
                delta = confidence[weighted] - confidence.get(before, float("-inf"))
            else:
                delta = 0
            outcomes = {"incumbent": before, "verified": selected, "rank_weighted": weighted,
                        **{f"guard_{gap:g}": weighted if confidence[weighted] > 0 and delta >= gap else before
                           for gap in (0., .75, 1.5, 3.)}}
            if rank_odds:
                outcomes.update({f"relative_{gap:g}": weighted if delta >= gap else before
                                 for gap in (.75, 2., 4.)})
            if raw_base is not None:
                outcomes.update(score_blends(row, confidence, raw_base, engine.policy["class_margin"]))
            tally.update(cases=1, offered=expected in confidence)
            tally.update({key: code == expected for key, code in outcomes.items()})
            details.append({"version": row["version"], "expected": expected, "predictions": outcomes})
        panels[name] = {"metrics": tally, "details": details,
                        "paired_cases_per_minute": len(rows) * 60 / (monotonic()-start)}
        print(name, tally, flush=True)
        save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": panels})


def mine(cfg):
    for file, expected in cfg["checkpoint_files"].items():
        if checksum(file) != expected:
            raise ValueError("Verifier checkpoint changed")
    existing = checked_rows(cfg["training"])
    originals = {(r["group_id"], r["version"], r["class_id"]): r
                 for r in checked_rows(cfg["mining_source"])}
    positives = [r for r in existing if r["target"] == "fits"]
    rng = Random(cfg["seed"])
    rng.shuffle(positives)
    rows, targets = [], []
    for row in positives[:cfg["groups"]]:
        raw = originals[row["group_id"], row["version"], row["class_id"]]
        evidence = raw.get("evidence") or original_evidence(raw)
        menu = [r for r in raw.get("source_menu", raw["options"]) if r != row["class_id"]]
        menu = list(dict.fromkeys(menu))
        if len(menu) < 4:
            continue
        rows.append({**row, "evidence": evidence, "decision_menu": [], "menus": {"wide": menu}})
        targets.append(row)
    engine = Engine("cuda", cfg["candidate"])
    engine.load_model()
    engine.model.load_inference_adapter(cfg["verifier"], "verifier")
    results = []
    observations = scores(engine, rows, cfg["width"], cfg.get("batch_size", 8))
    for row, reference, uncertainty in zip(rows, targets, observations, strict=True):
        catalog = engine.class_catalogs.get(row["version"], engine.catalogs[row["version"]])
        ranked = sorted(uncertainty, key=uncertainty.__getitem__, reverse=True)
        code = row["class_id"]
        caption = compact(label(catalog["Class"][code], "en"))
        ranked = [k for k in ranked if compact(label(catalog["Class"][k], "en")) != caption]
        if len(ranked) < 3:
            continue
        results.append(reference)
        for wrong in ranked[:3]:
            prompt = verify_prompt(catalog, row["version"], row["evidence"], wrong, row["locale"].split("-")[0])
            case = decision(row, prompt, "does not fit", ["fits", "does not fit"],
                            "class", "does not fit", proposed_class=wrong)
            results.append({**case, "mining_score": uncertainty[wrong]})
    filename = cfg["id"] + ".jsonl"
    write_rows(filename, results)
    hard = [r["mining_score"] for r in results if "mining_score" in r]
    metrics = {"path": filename, "sha256": checksum(ARTIFACTS / filename),
               "groups": len({r["group_id"] for r in results}), "examples": len(results),
               "false_fit_proposals": sum(margin > 0 for margin in hard),
               "mined_negative_proposals": len(hard)}
    save_json(ARTIFACTS / (cfg["id"] + ".json"), metrics)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    {"prepare": prepare, "evaluate": evaluate, "mine": mine}[cfg["mode"]](cfg)


if __name__ == "__main__":
    main()
