"""Fit a bounded chooser correction using the existing compact rerank scores."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from deliverables.WebTest.server import Engine
from runtime.decisions import CLASS_LIMIT, class_prompt, compact
from runtime.dense import DenseSearch
from runtime.infer import blend_ranked_classes, choose_scores, compact_class_scores, score_decisions
from tools.compare_search import original_evidence
from tools.embedding_session import lexical_channels, rank_candidates, retrieve
from tools.prepare_cases import ARTIFACTS, balanced
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def training_rows(spec, excluded, seed, limit):
    rows = checked_rows(spec)
    Random(seed).shuffle(rows)
    unique = {}
    for row in rows:
        if row["locale"].split("-")[0] != "de" or row["source"] not in {
            "Teacher-labelled DirtyInput product", "IXF realistic listing synthetic"
        }:
            continue
        evidence = (row.get("evidence") or original_evidence(row))[:720]
        if row["group_id"] not in excluded and compact(evidence):
            unique.setdefault(row["group_id"], {**row, "evidence": evidence})
    return balanced(unique.values(), limit, 1, seed)


def observation_blocks(engine, rows, block):
    model = engine.model
    for offset in range(0, len(rows), block):
        cases = rows[offset:offset + block]
        menus = [r["menus"]["wide"] for r in cases]
        compact_inputs = [(engine.catalogs[r["version"]], r["version"], r["evidence"], r["locale"], menu)
                          for r, menu in zip(cases, menus, strict=True)]
        with model.use_adapter("reranker"):
            compact_scores = compact_class_scores(model, compact_inputs, batch_size=model.class_rank_batch_size)
        decisions, prompts, design, target = [], [], [], []
        for row, wide, scores in zip(cases, menus, compact_scores, strict=True):
            menus64 = blend_ranked_classes(wide, scores, engine.policy["rerank_prefix"], CLASS_LIMIT,
                                           engine.policy["rerank_prior"])
            decisions.append(menus64)
            catalog = engine.class_catalogs.get(row["version"], engine.catalogs[row["version"]])
            prompts.append((class_prompt(catalog, row["version"], row["evidence"], menus64,
                                         row["locale"].split("-")[0]), len(menus64)))
            short_scores = torch.tensor([scores[code] for code in menus64])
            calibration = torch.zeros(CLASS_LIMIT + 1, 3)
            calibration[:len(menus64), 0] = (short_scores - short_scores.mean()) / short_scores.std().clamp_min(.1)
            log_rank = torch.arange(1, len(menus64) + 1).float().log()
            calibration[:len(menus64), 1] = log_rank.mean() - log_rank
            calibration[-1, 2] = 1
            design.append(calibration)
            expected = row["class_id"]
            target.append(menus64.index(expected) if expected in menus64 else CLASS_LIMIT)
        raw = torch.cat(list(score_decisions(model, prompts, batch_size=8))).cpu()
        logits = torch.cat((raw[:, :CLASS_LIMIT], raw[:, -1:]), dim=1)
        yield logits, torch.stack(design), torch.tensor(target), decisions


def observations(engine, cases):
    logits, feature, target, menus = zip(*observation_blocks(engine, cases, 12), strict=True)
    return torch.cat(logits), torch.cat(feature), torch.cat(target), [m for batch in menus for m in batch]


def fit(logits, features, target, regularization):
    weights = torch.zeros(features.shape[-1], requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], lr=.5, max_iter=75, line_search_fn="strong_wolfe")

    def gradient():
        optimizer.zero_grad()
        slope = 1.5 * weights.tanh()
        loss = cross_entropy(logits + features @ slope, target) + regularization * slope.square().sum()
        loss.backward()
        return loss

    optimizer.step(gradient)
    return 1.5 * weights.detach().tanh()


def assess(engine, rows, weights):
    logits, design, _, menus = observations(engine, rows)
    scores = {"incumbent": logits, "trained_chooser": logits + design @ weights}
    arms = {}
    for name, raw in scores.items():
        results = []
        for menu, (position, margin) in zip(menus, choose_scores(raw, engine.policy["class_unknown_bias"],
                                                                  engine.policy["class_rank_prior"]), strict=True):
            results.append(menu[position] if position < len(menu) and margin >= engine.policy["class_margin"] else None)
        arms[name] = {"correct": sum(code == row["class_id"] for code, row in zip(results, rows, strict=True)),
                      "abstained": results.count(None), "results": results}
    return {"cases": len(rows), "families": len({row["catalog_group"] for row in rows}), "arms": arms,
            "groups": len({row["group_id"] for row in rows}), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, expected in config["checkpoint_files"].items():
        if checksum(path) != expected:
            raise ValueError("The selected embedding checkpoint changed")
    spec = config["development_results"]
    if checksum(ARTIFACTS / spec["path"]) != spec["sha256"]:
        raise ValueError("The development comparison changed")
    panel = read_json(ARTIFACTS / spec["path"])["panels"]
    dev = {name: [r for r in item["arms"]["challenger"]["rows"] if r["locale"].split("-")[0] == "de"]
           for name, item in panel.items()}
    excluded = {r["group_id"] for rows in dev.values() for r in rows}
    excluded.update(row["group_id"] for source in config["held_out"] for row in checked_rows(source))
    selected = training_rows(config["training"], excluded, config["seed"], config["training_groups"])
    print("Training scope", len(selected), dict(Counter(row["source"] for row in selected)), flush=True)
    start = monotonic()
    engine = Engine("cuda", config["baseline_pointer"])
    if engine.pointer["manifest_sha256"] != config["baseline_manifest"]:
        raise ValueError("The class judge manifest changed")
    engine.load_model()
    engine.model.load_inference_adapter(config["challenger_dense"], "trained_retrieval")
    catalogs = {row["version"]: engine.catalogs[row["version"]] for row in selected}
    dense = DenseSearch(engine.model, catalogs, adapter="trained_retrieval")
    lexical = lexical_channels(engine.model, catalogs, selected)
    train = retrieve(selected, lexical, rank_candidates(dense, selected))
    logits, design, target, _ = observations(engine, train)
    weights = fit(logits, design, target, config["regularization"])
    report = {"weights": weights.tolist(), "training_groups": len(train),
              "training_eligible": int((target != CLASS_LIMIT).sum()),
              "training_families": len({r["catalog_group"] for r in train}), "panels": {}}
    print("Fitted correction", report, flush=True)
    for name, rows in dev.items():
        panel_start = monotonic()
        record = assess(engine, rows, weights)
        record["paired_cases_per_minute"] = len(rows) * 60 / (monotonic() - panel_start)
        report["panels"][name] = record
        report["seconds"] = monotonic() - start
        save_json(ARTIFACTS / f'{config["id"]}.json', report)
        print(name, len(rows), {arm: values["correct"] for arm, values in record["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
