"""Train and measure ETIM embedding search separately from the class judge."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

from runtime.dense import DenseSearch, describe, fuse_rankings, query_text, widen_rankings
from runtime.decisions import MAX_CLASS_LIMIT, MultiViewClassSearch
from runtime.model import ChoiceModel, verify_model_files
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS
from tools.gpu_capacity import wait_for_gpu
from tools.retrieval_session import checked_rows, checksum, model_inputs, read_json, save_json, title


def dense_channels(dense, rows):
    pairs = [(row["version"], row["evidence"]) for row in rows]
    return {"full": dense(pairs, MAX_CLASS_LIMIT * 2),
            "title": dense([(version, title(text)) for version, text in pairs], MAX_CLASS_LIMIT * 2)}


def lexical_channels(model, catalogs, rows):
    lexical = MultiViewClassSearch(catalogs)
    translations = []
    for offset in range(0, len(rows), 24):
        translations.extend(model.search_terms([row["evidence"] for row in rows[offset:offset + 24]]))
    return [[lexical.lookup(row["version"], row["evidence"], words, limit=width)
             for width in (64, MAX_CLASS_LIMIT)] for row, words in zip(rows, translations, strict=True)]


def compare(rows, lexical, rankings):
    for i, row in enumerate(rows):
        small, large = lexical[i]
        menu = row.setdefault("menus", {})
        for arm, lists in rankings.items():
            dense = lists[i]
            first = fuse_rankings(small, dense)
            menu[arm] = widen_rankings(first, large, dense, MAX_CLASS_LIMIT)
        row["lexical_menu"] = large
    arms = {}
    for key, lists in rankings.items():
        counts = Counter()
        for row, dense in zip(rows, lists, strict=True):
            code = row["class_id"]
            menu = row["menus"][key]
            counts.update(cases=1, dense1=code in dense[:1], dense16=code in dense[:16],
                          dense64=code in dense[:64], dense256=code in dense[:256],
                          hybrid16=code in menu[:16], hybrid64=code in menu[:64], hybrid256=code in menu)
        arms[key] = dict(counts)
    return arms


def diagnose(config, catalogs):
    rows = checked_rows(config["development"])
    selected = {r["version"] for r in rows}
    catalogs = {release: data for release, data in catalogs.items() if release in selected}
    model = model_inputs(config)
    started = monotonic()
    dense = DenseSearch(model, catalogs, adapter="retrieval")
    lexical = lexical_channels(model, catalogs, rows)
    arms = compare(rows, lexical, dense_channels(dense, rows))
    save_json(ARTIFACTS / f'{config["id"]}.json', {"metrics": arms, "rows": rows,
                                                 "seconds": monotonic() - started})
    print(arms, flush=True)


def rank_candidates(dense, rows):
    pairs = [(row["version"], row["evidence"]) for row in rows]
    return list(zip(dense(pairs), dense(pairs, MAX_CLASS_LIMIT * 2), strict=True))


def retrieve(rows, lexical, ranks):
    cases = []
    for row, (small, large), (dense, dense_wide) in zip(rows, lexical, ranks, strict=True):
        first = fuse_rankings(small, dense)
        wide = widen_rankings(first, large, dense_wide, MAX_CLASS_LIMIT)
        cases.append({**row, "menus": {"baseline": first, "wide": wide}, "dense": dense_wide})
    return cases


def coverage(rows):
    counts = Counter()
    for row in rows:
        code = row["class_id"]
        dense, wide = row["dense"], row["menus"]["wide"]
        counts.update(cases=1, dense1=code in dense[:1], dense16=code in dense[:16],
                      dense64=code in dense[:64], dense256=code in dense[:256],
                      hybrid64=code in row["menus"]["baseline"], hybrid256=code in wide)
    return dict(counts)


def select_training(config, dev, rng):
    seen = {row["group_id"] for row in dev}
    banks = {"native": [], "synthetic": []}
    rows = checked_rows(config["training"])
    native_prefixes = tuple(config.get("native_source_prefixes", ()))
    rng.shuffle(rows)
    for row in rows:
        group = row["group_id"]
        evidence = row.get("evidence") or original_evidence(row)
        if group in seen or not evidence:
            continue
        seen.add(group)
        native = row["source"] == "Teacher-labelled DirtyInput product" or row["source"].startswith(native_prefixes)
        bank = "native" if native else "synthetic"
        banks[bank].append({**row, "evidence": evidence})
    banks["synthetic"] = banks["synthetic"][:config["synthetic_limit"]]
    return banks


def mined_examples(banks, dense, catalogs, keep_anchor):
    result = {}
    positions = {release: {code: index for index, code in enumerate(codes)}
                 for release, (_, codes) in dense.vectors.items()}
    for name, rows in banks.items():
        neighbors = dense([(r["version"], r["evidence"]) for r in rows], 32)
        queries = [query_text(row["evidence"]) for row in rows]
        anchors = [None] * len(rows)
        if keep_anchor:
            with torch.no_grad():
                anchors = torch.cat([dense.embed(queries[offset:offset + 48]).float().cpu()
                                     for offset in range(0, len(queries), 48)])
        prepared = []
        for row, query, codes, anchor in zip(rows, queries, neighbors, anchors, strict=True):
            release = row["version"]
            entries = catalogs[release]["Class"]
            expected = row["class_id"]
            positive = expected, describe(entries[expected])
            negatives = [(code, describe(entries[code])) for code in codes if code != expected]
            negatives = list(dict.fromkeys(pair for pair in negatives if pair[1] != positive[1]))
            if negatives:
                ref = None
                if keep_anchor:
                    with torch.no_grad():
                        class_vector = dense.vectors[release][0][positions[release][expected]].float().cpu()
                        ref = torch.stack((anchor, class_vector))
                prepared.append((query, positive, negatives, ref))
        result[name] = prepared
    return result


def contrastive_loss(model, batch, rng, hard_count, recompute, retention, embed_microbatch=None):
    queries, positives, related, anchors = zip(*batch, strict=True)
    pool = list(positives)
    for neighbors in related:
        for candidate in rng.sample(neighbors, min(hard_count, len(neighbors))):
            if candidate not in pool:
                pool.append(candidate)
    texts = list(queries) + [caption for _, caption in pool]
    if recompute:
        block = embed_microbatch or len(texts)
        vectors = torch.cat([checkpoint(model.embed, texts[start:start + block], use_reentrant=False)
                             for start in range(0, len(texts), block)])
    else:
        vectors = model.embed(texts)
    width = len(batch)
    scores = (vectors[:width] @ vectors[width:].T) / .055
    targets = torch.arange(width, device=model.device)
    equivalent = torch.tensor([[code == other or caption == text for other, text in pool]
                               for code, caption in positives], device=model.device)
    equivalent[targets, targets] = False
    scores = scores.masked_fill(equivalent, -1e9)
    loss = .5 * (cross_entropy(scores, targets) + cross_entropy(scores[:, :width].T, targets))
    if retention:
        reference = torch.stack(anchors).transpose(0, 1).reshape(2 * width, -1).to(model.device)
        restored = torch.nn.functional.cosine_similarity(vectors[:2 * width], reference)
        loss += retention * (1 - restored.mean())
    return loss


def epoch_batches(rows, count, rng):
    if count == 0:
        while True:
            yield []
    if count > len(rows):
        raise ValueError("Training batch exceeds the source bank")
    order = list(rows)
    while True:
        rng.shuffle(order)
        for start in range(0, len(order) - count + 1, count):
            yield order[start:start + count]


def train(config, catalogs):
    rng = Random(config["seed"])
    torch.manual_seed(config["seed"])
    panels = {key: checked_rows(config[key]) for key in ("development", "secondary_development")}
    dev = [row for rows in panels.values() for row in rows]
    banks = select_training(config, dev, rng)
    releases = {row["version"] for row in dev} | {
        row["version"] for rows in banks.values() for row in rows}
    catalogs = {release: data for release, data in catalogs.items() if release in releases}
    dev_catalogs = {row["version"]: catalogs[row["version"]] for row in dev}
    ref = config["models"][0]
    verify_model_files(ref["download_path"], ref["files"])
    if fingerprint := config.get("initial_adapter_sha256"):
        weights = Path(config["dense_adapter"]) / "adapter_model.safetensors"
        if checksum(weights) != fingerprint:
            raise ValueError("Starting retrieval checkpoint changed")
    memory = config.get("gpu_headroom_mib")
    capacity = partial(wait_for_gpu, memory, config["gpu_wait_seconds"]) if memory else None
    model = ChoiceModel(ref["download_path"], config["dense_adapter"], training=True, cuda_capacity=capacity)
    optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], fused=True)
    frozen_lexical = {name: lexical_channels(model, dev_catalogs, rows)
                      for name, rows in panels.items()}
    incumbent = DenseSearch(model, catalogs)
    retention = config.get("retention_weight", 0)
    examples = mined_examples(banks, incumbent, catalogs, bool(retention))
    output = ARTIFACTS / config["id"]
    output.mkdir(exist_ok=True)
    started = monotonic()
    report = {"training": {key: len(rows) for key, rows in examples.items()}, "checkpoints": {}}
    width = config["batch_size"]
    native = round(width * config["native_fraction"])
    sizes = {"native": native, "synthetic": width - native}
    schedules = ({name: epoch_batches(rows, sizes[name], rng) for name, rows in examples.items()}
                 if config.get("one_pass_sampling") else {})
    visited = {name: set() for name in examples}
    losses = []
    for step in range(config["steps"] + 1):
        if step:
            model.model.train()
            optimizer.zero_grad(set_to_none=True)
            batch = []
            for name, rows in examples.items():
                subset = next(schedules[name]) if schedules else rng.sample(rows, sizes[name])
                batch.extend(subset)
                visited[name].update((query, positive[0]) for query, positive, _, _ in subset)
            loss = contrastive_loss(model, batch, rng, config["hard_negative_count"],
                                    config.get("checkpoint_embeddings", False), retention,
                                    config.get("embedding_microbatch"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(step, "mean_train_loss", round(sum(losses[-50:]) / 50, 4), flush=True)
        if step in (0, config["steps"], *config["checkpoints"]):
            checkpoint = f"step-{step:04d}" if step else "incumbent"
            if step:
                model.model.save_pretrained(output / checkpoint)
            dense = DenseSearch(model, dev_catalogs) if step else incumbent
            summary = {}
            for name, rows in panels.items():
                evaluation = retrieve(rows, frozen_lexical[name], rank_candidates(dense, rows))
                save_json(output / f"{checkpoint}-{name}.json", evaluation)
                summary[name] = coverage(evaluation)
            summary["seconds"] = round(monotonic() - started, 1)
            summary["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
            summary["visited_query_class_pairs"] = {name: len(rows) for name, rows in visited.items()}
            if losses:
                recent = losses[-50:]
                summary["recent_train_loss"] = sum(recent) / len(recent)
            report["checkpoints"][checkpoint] = summary
            save_json(output / "metrics.json", report)
            print(checkpoint, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    {"diagnose": diagnose, "train": train}[config.get("mode", "diagnose")](config, catalogs)


if __name__ == "__main__":
    main()
