"""Train a groupwise class verifier with memory-bounded candidate passes."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

from runtime.model import ChoiceModel, verify_model_files
from tools.gpu_capacity import wait_for_gpu
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def groups(rows, model):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append((model.encode(row["prompt"]), row["target"] == "fits", row["source"]))
    if any(sum(y for _, y, _ in group) != 1 or len(group) < 2 for group in grouped.values()):
        raise ValueError("Each ranking group requires one matching class and at least one hard negative")
    return dict(grouped)


def compact_scores(model, tokens):
    raw = model.logits(tokens, [2] * len(tokens))
    return torch.cat((raw[:, :2], raw[:, -1:]), dim=1)


def odds(logits):
    return logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=1)


def group_loss(model, examples, chunk, binary_weight):
    tokens, flags, _ = zip(*examples, strict=True)
    logits = torch.cat([
        checkpoint(lambda batch: compact_scores(model, batch), tokens[start:start+chunk], use_reentrant=False)
        for start in range(0, len(tokens), chunk)
    ])
    positive = flags.index(True)
    targeted = torch.tensor([0 if fit else 1 for fit in flags], device=model.device)
    rank_loss = cross_entropy(odds(logits).unsqueeze(0), torch.tensor([positive], device=model.device))
    return (1 - binary_weight) * rank_loss + binary_weight * cross_entropy(logits, targeted)


def validate(model, dev, chunk):
    counter = Counter()
    groups_by_source = defaultdict(Counter)
    model.model.eval()
    with torch.inference_mode():
        for examples in dev.values():
            tokens, flags, origins = zip(*examples, strict=True)
            logits = torch.cat([compact_scores(model, list(tokens[i:i+chunk]))
                                for i in range(0, len(tokens), chunk)])
            winner = flags[int(odds(logits).argmax())]
            labels = logits.argmax(dim=1).tolist()
            for bucket in (counter, groups_by_source[origins[0]]):
                bucket.update(groups=1, correct=winner, positive=sum(flags), negative=len(flags)-sum(flags),
                              positive_correct=sum(y and k == 0 for y, k in zip(flags, labels, strict=True)),
                              negative_correct=sum(not y and k == 1 for y, k in zip(flags, labels, strict=True)))
    return {"overall": dict(counter), "by_source": dict(groups_by_source)}


def training_order(train, rng, priorities):
    identifiers = list(train)
    if not priorities:
        rng.shuffle(identifiers)
        return identifiers

    def weight(group):
        source = train[group][0][2]
        return next((value for prefix, value in priorities.items() if source.startswith(prefix)), 1.)

    return sorted(identifiers, key=lambda group: rng.expovariate(weight(group)), reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    seed = cfg["seed"]
    rng = Random(seed)
    torch.manual_seed(seed)
    ref = cfg["models"][0]
    verify_model_files(ref["download_path"], ref["files"])
    adapter = Path(cfg["adapter"])
    if checksum(adapter / "adapter_model.safetensors") != cfg["adapter_sha256"]:
        raise ValueError("Starting checkpoint changed")
    memory = cfg.get("gpu_headroom_mib")
    capacity = partial(wait_for_gpu, memory, cfg["gpu_wait_seconds"]) if memory else None
    model = ChoiceModel(ref["download_path"], adapter.as_posix(), training=True, cuda_capacity=capacity)
    train = groups(checked_rows(cfg["training"]), model)
    dev = groups(checked_rows(cfg["development"]), model)
    if train.keys() & dev.keys():
        raise ValueError("Model training and validation groups overlap")
    parameters = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], fused=True)
    out = ARTIFACTS / cfg["id"]
    out.mkdir(exist_ok=True)
    start = monotonic()
    report = {"training_groups": len(train), "validation_groups": len(dev), "checkpoints": {}}
    visited = set()
    priorities = cfg.get("sampling_priorities", {})
    if any(value <= 0 for value in priorities.values()):
        raise ValueError("Sample priorities must be positive")
    schedule = []
    losses = []

    def review(name):
        result = validate(model, dev, cfg["eval_batch_size"])
        result.update(seconds=round(monotonic()-start, 2), unique_training_groups=len(visited),
                      visited_by_source=Counter(train[group][0][2] for group in visited),
                      peak_gpu_bytes=torch.cuda.max_memory_allocated())
        report["checkpoints"][name] = result
        save_json(out / "metrics.json", report)
        print(name, result, flush=True)

    review("starting_adapter")
    for n in range(1, cfg["steps"]+1):
        if not schedule:
            schedule = training_order(train, rng, priorities)
        group = schedule.pop()
        examples = train[group]
        visited.add(group)
        model.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = group_loss(model, examples, cfg["microbatch"], cfg["binary_weight"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        losses.append(loss.item())
        if n % 100 == 0:
            print(n, "groups", len(visited), "mean loss", round(sum(losses[-100:]) / 100, 4), flush=True)
        if n in cfg["checkpoints"] or n == cfg["steps"]:
            name = f"step-{n:04d}"
            model.model.save_pretrained(out / name)
            review(name)


if __name__ == "__main__":
    main()
