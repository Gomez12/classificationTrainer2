"""Continue ETIM dense retrieval with German queries and nearby catalog negatives."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy

from runtime.decisions import CLASS_LIMIT, MultiViewClassSearch, label
from runtime.dense import DenseSearch, describe, fuse_rankings, query_text
from runtime.model import ChoiceModel, verify_model_files
from tools.compare_search import original_evidence
from tools.retrieval_session import checked_rows, read_json, save_json
from tools.prepare_cases import ARTIFACTS


def recall(dense, rows, lexical):
    ranking = dense([(row["version"], row["evidence"]) for row in rows])
    counts = Counter()
    for row, semantic, words in zip(rows, ranking, lexical, strict=True):
        expected = row["class_id"]
        counts.update(cases=1, dense_top_1=expected in semantic[:1], dense_top_16=expected in semantic[:16],
                      dense_top_64=expected in semantic[:CLASS_LIMIT],
                      hybrid_top_64=expected in fuse_rankings(words, semantic))
    return dict(counts)


def batch_loss(model, catalogs, rows, nearby, rng):
    texts, captions, positives, negatives = [], [], [], []
    for row in rows:
        classes = catalogs[row["version"]]["Class"]
        code = row["class_id"]
        texts.append(query_text(original_evidence(row)))
        captions.append(describe(classes[code]))
        positives.append(code)
        distractor = rng.choice(nearby[row["version"], code])
        negatives.append((distractor, describe(classes[distractor])))

    negatives = list(dict.fromkeys(pair for pair in negatives if pair[0] not in positives))
    vectors = model.embed(texts + captions + [entry for _, entry in negatives])
    count = len(rows)
    scores = (vectors[:count] @ vectors[count:].T) / .06
    codes = positives + [code for code, _ in negatives]
    equivalents = torch.tensor([[code == other for other in codes] for code in positives], device=model.device)
    targets = torch.arange(count, device=model.device)
    equivalents[targets, targets] = False
    scores = scores.masked_fill(equivalents, -1e9)
    return .5 * (cross_entropy(scores, targets) + cross_entropy(scores[:, :count].T, targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    rng = Random(config["seed"])
    torch.manual_seed(config["seed"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    train = [row for row in checked_rows(config["training"]) if len(row["options"]) > 1]
    dev = checked_rows(config["development"])
    dev_catalogs = {release: catalogs[release] for release in sorted({row["version"] for row in dev})}
    ref = config["models"][0]
    verify_model_files(ref["download_path"], ref["files"])
    model = ChoiceModel(ref["download_path"], config["adapter"], training=True)
    lexical = MultiViewClassSearch(catalogs)
    nearby = {}
    for row in train:
        release, code = row["version"], row["class_id"]
        if (release, code) in nearby:
            continue
        caption = label(catalogs[release]["Class"][code], "en")
        close = [option for option in lexical.lookup(release, caption, limit=16) if option != code]
        nearby[release, code] = close[:8] or [option for option in row["options"] if option != code]
    terms = []
    for start in range(0, len(dev), 20):
        terms.extend(model.search_terms([row["evidence"] for row in dev[start:start + 20]]))
    rankings = [lexical.lookup(row["version"], row["evidence"], term) for row, term in zip(dev, terms, strict=True)]

    output = ARTIFACTS / config["id"]
    output.mkdir(exist_ok=True)
    report = {}
    optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], fused=True)
    loss_curve = []
    started = monotonic()
    for step in range(config["steps"] + 1):
        if step:
            model.model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, catalogs, rng.sample(train, config["batch_size"]), nearby, rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            loss_curve.append(loss.item())
            if step % 25 == 0:
                print(step, f"loss={sum(loss_curve[-25:]) / 25:.4f}", flush=True)
        if step in (0, config["steps"], *config["checkpoints"]):
            checkpoint = f"step-{step:04d}" if step else "starting_adapter"
            if step:
                model.model.save_pretrained(output / checkpoint)
            counts = recall(DenseSearch(model, dev_catalogs), dev, rankings)
            report[checkpoint] = {**counts, "elapsed_seconds": monotonic() - started,
                                  "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            save_json(output / "metrics.json", report)
            print(checkpoint, json.dumps(report[checkpoint]), flush=True)


if __name__ == "__main__":
    main()
