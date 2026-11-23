"""Fit one balanced model-choice adapter and compare both weights on a frozen confirmation split."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from resource import RUSAGE_SELF, getrusage
from time import monotonic

from baseline import LETTERS, PROMPT, choices, load_runtime, predict, prompt, summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from scale import GOLDEN, GOLDEN_MANIFEST, TRAINING, TRAINING_MANIFEST, export_products, read_golden
from teacher import FOLDER, PROGRESS, update_current


def training_schedule(manifest, count, seed, blocked):
    """Draw one multilingual record per category family across all level-1 branches."""
    if digest(TRAINING) != manifest["sha256"]:
        raise ValueError("The retained generated training data changed")
    samples = {}
    with gzip.open(TRAINING, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            group = record["family"]
            if group in blocked:
                raise ValueError("Golden Synthetic overlaps the generated training groups")
            key = sha256(f"{seed}|{record['id']}".encode()).digest()
            if group not in samples or key < samples[group][0]:
                samples[group] = (key, record)
    if len(samples) != manifest["families"]:
        raise ValueError("The eligible training family count changed")
    buckets = defaultdict(deque)
    for _, record in sorted(samples.values(), key=lambda choice: choice[0]):
        buckets[record["family"].split("/")[0]].append(record)
    result = []
    while len(result) < count:
        available = [bucket for bucket in buckets.values() if bucket]
        if not available:
            raise ValueError("The fit requires an independent category family per update")
        for bucket in available:
            result.append(bucket.popleft())
            if len(result) == count:
                break
    return result


def supervision(catalog, lexical, role, product, expected, policy, rng, target_letter):
    pool = choices(lexical, role, product, policy)
    family = expected.rsplit("/", 1)[0]
    labels = {label.casefold() for label in catalog.nodes[expected].values()}
    candidates = [
        leaf for leaf in pool if leaf != expected and labels.isdisjoint(
            label.casefold() for label in catalog.nodes[leaf].values())
    ]
    sibling = [leaf for leaf in catalog.leaves if leaf.startswith(family + "/") and leaf != expected
               and labels.isdisjoint(label.casefold() for label in catalog.nodes[leaf].values())]
    rng.shuffle(sibling)
    distractors = list(dict.fromkeys(sibling[:2] + candidates + sibling))
    if len(distractors) < 8:
        candidates = [leaf for leaf, _ in role.rank(product.evidence, product.language) if leaf not in distractors
                      and leaf != expected and labels.isdisjoint(label.casefold() for label in catalog.nodes[leaf].values())]
        distractors.extend(candidates[:8 - len(distractors)])
    if len(distractors) < 8:
        supplement = rng.sample(list(catalog.leaves), 12)
        distractors.extend(leaf for leaf in supplement if leaf not in distractors and leaf != expected
                           and labels.isdisjoint(label.casefold() for label in catalog.nodes[leaf].values()))
    menu = distractors[:8 if target_letter == "X" else 7]
    rng.shuffle(menu)
    if target_letter != "X":
        menu.insert(LETTERS.index(target_letter), expected)
    if len(set(menu)) != 8:
        raise ValueError("Supervision requires eight distinct valid options")
    return menu


def reliability(rows):
    bins = defaultdict(Counter)
    for row in rows:
        if not row["prediction"] or row["gap"] is None:
            continue
        gap = row["gap"]
        key = "1 to 2" if gap < 2.0 else "2 to 4" if gap < 4.0 else "4 or more"
        bins[key]["issued"] += 1
        bins[key]["correct"] += bool(row["expected"] == row["prediction"])
    return bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    entry_time = monotonic()
    config = read_json(args.config)
    progress = read_json(PROGRESS)
    for path, fingerprint in config["inputs"].items():
        if digest(ROOT / path) != fingerprint:
            raise ValueError(f"The frozen training or evaluation input changed: {path}")
    if read_json(GOLDEN_MANIFEST)["sha256"] != digest(GOLDEN):
        raise ValueError("The pinned confirmation dataset changed")
    training = read_json(TRAINING_MANIFEST)
    update_current(phase="Preparing a branch-balanced fit across disjoint catalog families")
    catalog, lexical, role, parse = load_runtime()
    cases = read_golden(catalog)
    confirmation = [row for row in cases if row["split"] == "confirmation"]
    products = export_products(confirmation, parse)
    seed, steps = config["seed"], config["steps"]
    schedule = training_schedule(training, steps, seed, {row["group"] for row in cases})
    instructions = PROMPT.read_text(encoding="utf-8")
    policy, cutoff = config["policy"], config["threshold"]

    from peft import LoraConfig, get_peft_model
    from runtime.ingest import Product
    from runtime.semantic import SemanticModel

    reference = progress["model"]
    model = SemanticModel(ROOT / reference["download_path"], reference)
    torch = model.torch
    if model.device != "mps":
        raise ValueError("This bounded training configuration requires local Apple Metal")
    torch.manual_seed(seed)
    layers = config["attention_layers"]
    target = r".*layers\.(?:" + "|".join(map(str, layers)) + r")\.self_attn\.(q_proj|v_proj)"
    if sum(bool(re.fullmatch(target, name)) for name, _ in model.model.named_modules()) != 2 * len(layers):
        raise ValueError("The pinned model LoRA parameter targets changed")
    adapted = get_peft_model(model.model, LoraConfig(
        r=config["rank"], lora_alpha=2 * config["rank"], target_modules=target,
        lora_dropout=0.0, task_type="CAUSAL_LM",
    ))
    adapted.train()
    parameters = [parameter for parameter in adapted.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    rng = Random(seed)
    session_stop = monotonic() + (datetime.fromisoformat(progress["deadline"]) - datetime.now(timezone.utc)).total_seconds()
    comparison_stop = min(entry_time + 875, session_stop)
    fit_stop = min(entry_time + config["fit_seconds"], comparison_stop - 260)
    events = []
    checkpoints = {}
    bands, languages, outcomes = Counter(), Counter(), Counter()
    allocated = "".join(rng.sample(list(LETTERS), len(LETTERS)))
    fit_started = monotonic()

    def save_checkpoint():
        directory = FOLDER / f"catalog-choice-step-{len(events):03d}"
        adapted.save_pretrained(directory, safe_serialization=True)
        torch.save(optimizer.state_dict(), directory / "optimizer.pt")
        write_json(directory / "training.json", {"events": events, "seed": seed, "training_sha256": training["sha256"],
                                                 "model_revision": reference["revision"], "config": config})
        checkpoints[str(len(events))] = {
            "path": directory.relative_to(ROOT).as_posix(), "steps": len(events),
            "files": {artifact.name: digest(artifact) for artifact in directory.iterdir() if artifact.is_file()},
        }

    last_update = 0
    for index, row in enumerate(schedule):
        if monotonic() >= fit_stop:
            break
        role_key = row["family"].split("/")[0]
        answer = "X" if (index + 1) % 5 == 0 else allocated[sum(outcomes[ch] for ch in LETTERS) % len(LETTERS)]
        product = Product("synthetic", row["id"], row["id"], None, row["evidence"], row["language"])
        menu = supervision(catalog, lexical, role, product, row["expected"], policy, rng, answer)
        text = prompt(product, catalog, menu, instructions)
        optimizer.zero_grad(set_to_none=True)
        encoded = model.encode(text)
        logits = adapted(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1]
        groups = torch.stack([logits[model.tokens[letter]].max() for letter in LETTERS + "X"]).float()
        label = torch.tensor([(LETTERS + "X").index(answer)], device=model.device)
        loss = torch.nn.functional.cross_entropy(groups.unsqueeze(0), label)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite model training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        outcomes[answer] += 1
        languages[row["language"]] += 1
        bands[role_key] += 1
        events.append({"product": row["id"], "family": row["family"], "answer": answer,
                       "loss": round(float(loss.detach()), 6), "options": menu})
        if len(events) % config["checkpoint_every"] == 0:
            save_checkpoint()
        if monotonic() - last_update > 12:
            last_update = monotonic()
            update_current(training={"completed_updates": len(events), "planned_updates": steps,
                                     "catalog_branches_seen": len(bands), "first_loss": events[0]["loss"],
                                     "latest_loss": events[-1]["loss"]},
                           phase=f"Completed {len(events)} model optimizer updates")
    if not events:
        raise TimeoutError("The bounded interval did not complete any optimizer updates")
    if str(len(events)) not in checkpoints:
        save_checkpoint()
    summary = {
        "completed_updates": len(events), "planned_updates": steps, "groups": len(events),
        "catalog_branches_seen": len(bands), "languages": dict(languages), "answer_targets": dict(outcomes),
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "first_loss": events[0]["loss"], "last_loss": events[-1]["loss"],
        "seconds": round(monotonic() - fit_started, 3),
        "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss,
    }
    checkpoint = checkpoints[str(len(events))]
    update_current(training=summary, checkpoint=checkpoint, checkpoints=checkpoints, device=model.device,
                   phase="Comparing untouched and fitted LFM3 on identical held-out catalog menus")

    adapted.eval()
    model.model = adapted
    from contextlib import nullcontext

    traces = defaultdict(list)
    trace = FOLDER / "confirmation.jsonl"
    measured = monotonic()
    with trace.open("x", encoding="utf-8") as output:
        for index, case in enumerate(confirmation):
            if monotonic() >= comparison_stop - 15:
                break
            product = products[case["id"]]
            menu = choices(lexical, role, product, policy)
            arm_order = ("base", "fitted") if index % 2 else ("fitted", "base")
            for arm in arm_order:
                with adapted.disable_adapter() if arm == "base" else nullcontext():
                    predicted, seconds, gap, answer = predict(model, catalog, product, menu, instructions, cutoff)
                row = {**{key: case[key] for key in ("id", "group", "expected", "language", "format")},
                       "arm": arm, "prediction": predicted, "menu": menu, "seconds": seconds, "gap": gap, "answer": answer}
                traces[arm].append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if (index + 1) % 4 == 0:
                update_current(phase=f"Measured {index + 1} before/after confirmation pairs",
                               scores={"Golden Synthetic confirmation": {key: summarize(rows) for key, rows in traces.items()}})
    receipt = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    scores = {"Golden Synthetic confirmation": {key: summarize(traces[key]) for key in ("base", "fitted")}}
    bands = {key: reliability(rows) for key, rows in traces.items()}
    write_json(FOLDER / "confirmation-result.json", {"scores": scores, "trace": receipt, "training": summary,
               "checkpoint": checkpoint, "completed_pairs": len(traces["base"]), "target_pairs": len(confirmation),
               "elapsed_seconds": round(monotonic() - measured, 3), "uncalibrated_margin_bins": bands})
    update_current(scores=scores, diagnostics=receipt, uncalibrated_margin_bins=bands,
                   phase="Saved the LoRA checkpoint, matched classification metrics and diagnostic score bands")


if __name__ == "__main__":
    main()
