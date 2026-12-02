"""Compare class decision signals on matched development groups."""

import argparse
from collections import Counter
from math import log1p
from random import Random

import torch
from deliverables.WebTest.server import Engine
from runtime.decisions import class_prompt
from runtime.infer import compact_class_scores, score_decisions
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checksum, read_json, save_json


def assess(engine, rows, seed):
    rng = Random(seed)
    model = engine.model
    counts = Counter()
    details = []
    for start in range(0, len(rows), 12):
        cases = rows[start:start + 12]
        inputs = [(engine.catalogs[r["version"]], r["version"], r["evidence"], r["locale"], r["menus"]["wide"])
                  for r in cases]
        with model.use_adapter("reranker"):
            compact = compact_class_scores(model, inputs, batch_size=8)
        prompts, menus = [], []
        for row in cases:
            catalog = engine.class_catalogs.get(row["version"], engine.catalogs[row["version"]])
            versions = [row["decision_menu"][:]]
            for _ in range(3):
                menu = versions[0][:]
                rng.shuffle(menu)
                versions.append(menu)
            menus.append(versions)
            prompts.extend((class_prompt(catalog, row["version"], row["evidence"], menu,
                                         row["locale"].split("-")[0]), len(menu)) for menu in versions)
        logits = torch.cat(list(score_decisions(model, prompts, batch_size=8))).cpu()
        for i, (row, ranks, versions) in enumerate(zip(cases, compact, menus, strict=True)):
            scores = Counter()
            for menu, logit in zip(versions, logits[i * 4:i * 4 + 4], strict=True):
                scores.update(dict(zip(menu, (logit[:len(menu)] - logit[-1]).tolist(), strict=True)))
            original = versions[0]
            wide = row["menus"]["wide"]
            result = {"incumbent": row["prior_class"],
                      "ensemble": max(scores, key=scores.get),
                      "compact": max(wide, key=ranks.get),
                      "compact_prior": max(wide, key=lambda code: ranks[code] - .65 * log1p(wide.index(code))),
                      "retrieval": wide[0]}
            counts.update(cases=1, final_offered=row["class_id"] in original,
                          wide_offered=row["class_id"] in wide)
            counts.update({key: val == row["class_id"] for key, val in result.items()})
            details.append({"expected": row["class_id"], "version": row["version"], "predictions": result})
    return dict(counts), details


def trained_decisions(engine, rows):
    model = engine.model
    for start in range(0, len(rows), 12):
        cases = rows[start:start + 12]
        inputs = [(engine.class_catalogs.get(r["version"], engine.catalogs[r["version"]]),
                   r["version"], r["evidence"], r["locale"].split("-")[0], r["decision_menu"])
                  for r in cases]
        with model.use_adapter("narrow"):
            rankings = compact_class_scores(model, inputs, chunk_size=8, batch_size=16)
        prompts = [(class_prompt(catalog, version, evidence, menu, locale), len(menu))
                   for catalog, version, evidence, locale, menu in inputs]
        raw = torch.cat(list(score_decisions(model, prompts, batch_size=8))).cpu()
        for row, logits, ranks in zip(cases, raw, rankings, strict=True):
            menu = row["decision_menu"]
            ordered = torch.tensor([ranks[c] for c in menu])
            scaled = (ordered - ordered.mean()) / ordered.std().clamp_min(.15)
            prediction = {"incumbent": row["prior_class"], "narrow": menu[int(ordered.argmax())]}
            for weight in (.5, 1.0, 2.0):
                scores = torch.cat((logits[:len(menu)] + weight * scaled, logits[-1:]))
                top = scores.topk(2)
                position = int(top.indices[0])
                prediction[f"blend_{weight:g}"] = menu[position] if (
                    position < len(menu) and top.values[0] - top.values[1] >= engine.policy["class_margin"]
                ) else None
            yield prediction


def measure_trained(engine, rows):
    counts, details = Counter(), []
    for row, predictions in zip(rows, trained_decisions(engine, rows), strict=True):
        counts.update(cases=1, final_offered=row["class_id"] in row["decision_menu"])
        counts.update({key: val == row["class_id"] for key, val in predictions.items()})
        details.append({"expected": row["class_id"], "version": row["version"], "predictions": predictions})
    return dict(counts), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    source = ARTIFACTS / cfg["development"]["path"]
    if checksum(source) != cfg["development"]["sha256"]:
        raise ValueError("Development fingerprint changed")
    engine = Engine("cuda", cfg["candidate"])
    engine.load_model()
    if checkpoint := cfg.get("narrow_checkpoint"):
        for path, expected in cfg["checkpoint_files"].items():
            if checksum(path) != expected:
                raise ValueError("Class adapter fingerprint changed")
        engine.model.load_inference_adapter(checkpoint, "narrow")
    output = {}
    for key, panel in read_json(source)["panels"].items():
        arm = panel["arms"]["challenger"]
        rows = [{**r, "prior_class": o["class_id"]} for r, o in zip(arm["rows"], arm["outcomes"], strict=True)]
        metrics, details = measure_trained(engine, rows) if checkpoint else assess(engine, rows, cfg["seed"])
        output[key] = {"metrics": metrics, "details": details}
        print(key, metrics, flush=True)
        save_json(ARTIFACTS / (cfg["id"] + ".json"), output)


if __name__ == "__main__":
    main()
