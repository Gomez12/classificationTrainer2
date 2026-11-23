"""Probe padded choice scoring for higher-throughput small-model training."""

import argparse
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from adapter_trials import load_adapter
from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import TASK, page
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from train import ranking_example, training_inventory


def token_groups(logits, groups, adjustments, torch):
    weights = torch.stack([logits[tokens].max() for tokens in groups])
    return weights + torch.as_tensor(adjustments, dtype=weights.dtype, device=weights.device)


def single_logits(model, item):
    return model(**item, logits_to_keep=1, use_cache=False).logits[0, -1].float()


def padded_logits(model, items, pad, torch):
    device = items[0]["input_ids"].device
    lengths = [item["input_ids"].size(1) for item in items]
    maximum = max(lengths)
    tokens = torch.full((len(items), maximum), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for number, (item, length) in enumerate(zip(items, lengths, strict=True)):
        tokens[number, :length] = item["input_ids"][0]
        mask[number, :length] = item["attention_mask"][0]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    examples = torch.arange(len(items), device=device)
    ends = torch.as_tensor(lengths, device=device) - 1
    return base.lm_head(hidden[examples, ends]).float()


def synchronize(torch, device):
    if device in ("mps", "cuda"):
        getattr(torch, device).synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    controls = spec["batch_controls"]
    folder, number = args.spec.parent, spec["round"]
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    progress = read_json(folder / "progress.json")
    results = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
               "started_at": now(), "table": {}, "release_eligible": False}

    def publish(phase):
        results.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", results)
        page(report, progress, results)

    publish("Loading the pinned model and disjoint choice-training articles")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("Pinned classification bundle changed")
    dataset = TASK / "datasets/syntheticdata" / f"{identifier(controls['dataset'])}.jsonl"
    if digest(dataset) != controls["dataset_sha256"]:
        raise ValueError("Training examples changed")
    rows, _ = training_inventory(dataset)
    rng = Random(spec["sample_seed"])
    rows = rng.sample(rows, controls["articles"])
    package = "training_choice_batch_probe"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    torch = model.torch
    if spec.get("adapter"):
        model.model = load_adapter(ROOT, model.model, spec["adapter"])
    base = model.model
    context = nullcontext
    if controls.get("gradient_probe"):
        base.train()
        if spec.get("adapter"):
            for name, parameter in base.named_parameters():
                parameter.requires_grad_("lora_" in name)
        if not spec.get("adapter") or not any(p.requires_grad for p in base.parameters()):
            raise ValueError("Backward comparison needs a trainable adapter")
    else:
        base.eval()
        context = torch.inference_mode
    results["device"] = model.device
    runtime = import_module(f"{package}.classifier")
    lexical = runtime.MachineFunctionSearch(engine.catalog, engine.search)
    search = RoleExpansionSearch(engine.catalog, engine.search, ROLE_REPLACEMENT_MODE)
    search.attach(lexical, training_tail=True)
    formatter = import_module(f"{package}.semantic").messages
    with TemporaryDirectory(dir=folder) as temporary:
        products = supplier_products(rows, Path(temporary), parse)
    prepared = []
    for index, row in enumerate(rows, 1):
        event = ranking_example(engine, products[row["id"]], row, lexical, rng, formatter, require_supported=True,
                                withhold_expected=index % 4 == 0, preserve_original=True)
        messages, groups, target, adjustments, purpose, _ = event
        prepared.append((model.encode(messages), groups, target, adjustments, purpose))
    results["scope"] = {"training_only": True, "articles": len(prepared),
                        "lengths": [row[0]["input_ids"].size(1) for row in prepared],
                        "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]})}
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    with torch.inference_mode():
        _ = single_logits(base, prepared[0][0])
        _ = padded_logits(base, [r[0] for r in prepared[:2]], pad, torch)
    synchronize(torch, model.device)
    reference = None
    for size in (1, *controls["batch_sizes"]):
        if monotonic() > args.deadline - 25:
            break
        batch_times, scores = [], []
        for offset in range(0, len(prepared), size):
            if monotonic() > args.deadline - 15:
                break
            sample = prepared[offset:offset + size]
            base.zero_grad(set_to_none=True)
            started = perf_counter()
            with context():
                logits = (single_logits(base, sample[0][0]).unsqueeze(0) if size == 1 else
                          padded_logits(base, [r[0] for r in sample], pad, torch))
                options = [token_groups(v, row[1], row[3], torch) for v, row in zip(logits, sample, strict=True)]
                if controls.get("gradient_probe"):
                    losses = [torch.nn.functional.cross_entropy(weights.unsqueeze(0),
                                  torch.tensor([row[2]], device=weights.device))
                              for row, weights in zip(sample, options, strict=True)]
                    torch.stack(losses).mean().backward()
            synchronize(torch, model.device)
            batch_times.append(perf_counter() - started)
            scores.extend(t.detach().cpu() for t in options)
        if reference is None:
            reference = scores
        paired = list(zip(reference, scores))
        result = {"articles": len(scores), "paired": len(paired), "total_seconds": sum(batch_times),
                  "median_batch_seconds": median(batch_times) if batch_times else None,
                  "choice_changes": sum(int(a.argmax()) != int(b.argmax()) for a, b in paired),
                  "max_score_change": max((float((a - b).abs().max()) for a, b in paired), default=None)}
        results["table"][str(size)] = result
        publish(f"Measured scoring for up to {size} articles per forward pass")
    results["status"] = ("measured" if len(results["table"]) == 1 + len(controls["batch_sizes"])
                         and all(x["articles"] == len(prepared) for x in results["table"].values()) else "partial")
    publish("Saved model choice scores and batch timing comparability")


if __name__ == "__main__":
    main()
