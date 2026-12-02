"""Compare grounded title overrides and model-normalized class evidence."""

import argparse
from collections import Counter
from time import monotonic

import torch

from deliverables.WebTest.server import Engine
from runtime.decisions import class_prompt
from runtime.infer import score_decisions
from tools.ordered_anchors import load_anchors, title_anchor
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checksum, read_json, save_json


def pick(menu, scores, margin):
    ranked = torch.cat((scores[:len(menu)], scores[-1:])).topk(2)
    selected = int(ranked.indices[0])
    return menu[selected] if selected < len(menu) and ranked.values[0] - ranked.values[1] >= margin else None


def predictions(engine, rules, rows):
    result = []
    model = engine.model
    margin = engine.policy["class_margin"]
    for offset in range(0, len(rows), 16):
        batch = rows[offset:offset + 16]
        german = [r for r in batch if r["locale"].split("-")[0] == "de"]
        translated = model.search_terms([r["evidence"] for r in german]) if german else ()
        by_group = dict(zip((r["group_id"] for r in german), translated, strict=True))
        prompts = []
        for row in german:
            menu = row["decision_menu"]
            catalog = engine.class_catalogs.get(row["version"], engine.catalogs[row["version"]])
            scoped = "Product type hint: " + by_group[row["group_id"]][:160] + " | " + row["evidence"]
            prompts.extend((class_prompt(catalog, row["version"], evidence, menu, "de"), len(menu))
                           for evidence in (row["evidence"], scoped))
        scores = torch.cat(list(score_decisions(model, prompts, batch_size=8))).cpu() if prompts else ()
        proposals = iter(zip(scores[::2], scores[1::2], strict=True))
        for row in batch:
            incumbent = row["prior_class"]
            if row["locale"].split("-")[0] == "de":
                old, normalized = next(proposals)
                normalized_pick = pick(row["decision_menu"], normalized, margin)
                blended = pick(row["decision_menu"], (old + normalized) / 2, margin)
            else:
                normalized_pick = blended = incumbent
            anchor = title_anchor(row["locale"], row["evidence"], row["menus"]["wide"], rules)
            result.append({"incumbent": incumbent, "normalized": normalized_pick, "context_blend": blended,
                           "anchored": anchor or incumbent, "combined": anchor or blended,
                           "anchor": anchor, "generated_hint": by_group.get(row["group_id"], "")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    spec = cfg["development"]
    p = ARTIFACTS / spec["path"]
    if checksum(p) != spec["sha256"]:
        raise ValueError("Development fingerprint changed")
    start = monotonic()
    engine = Engine("cuda", cfg["candidate"])
    engine.load_model()
    rules = load_anchors(cfg["anchors"], engine.catalogs)
    output = {}
    for name, panel in read_json(p)["panels"].items():
        source = panel["arms"]["challenger"]
        rows = [{**r, "prior_class": o["class_id"]} for r, o in zip(source["rows"], source["outcomes"], strict=True)]
        observations = predictions(engine, rules, rows)
        totals, details = Counter(), []
        for row, scores in zip(rows, observations, strict=True):
            totals.update(cases=1, triggered=scores["anchor"] is not None,
                          anchor_matched=scores["anchor"] == row["class_id"])
            totals.update({key: scores[key] == row["class_id"] for key in
                           ("incumbent", "normalized", "context_blend", "anchored", "combined")})
            details.append({"expected": row["class_id"], "version": row["version"], "predictions": scores})
        output[name] = {"metrics": totals, "details": details}
        print(name, totals, flush=True)
        save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": output, "seconds": monotonic() - start})


if __name__ == "__main__":
    main()
