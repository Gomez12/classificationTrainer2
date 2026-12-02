"""Adapt LFM3 to retrieve GPC bricks by comparing learned representations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from time import monotonic

from catalog import TASK, load_catalog
from semantic import ABSTAIN, ASSETS, digest, read_tsv, setup


def description(entry):
    return entry["title"] + ". " + entry["includes"][:300]


def embed(torch, tokenizer, decoder, texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=160,
                      return_tensors="pt").to(next(decoder.parameters()).device)
    token_vectors = decoder(**batch, use_cache=False).last_hidden_state.float()
    mask = batch.attention_mask.unsqueeze(-1)
    mean = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return mean


def normalize(torch, vectors):
    return torch.nn.functional.normalize(vectors, dim=-1)


def catalog_index(torch, tok, decoder, catalog, bricks, output, batch_size):
    cache = output / "catalog-vectors.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
        if data["codes"] == bricks:
            return data["vectors"].cuda()
    with torch.no_grad():
        vectors = torch.cat([
            embed(torch, tok, decoder, [description(catalog[code]) for code in bricks[start:start + batch_size]])
            for start in range(0, len(bricks), batch_size)
        ])
    torch.save({"codes": bricks, "vectors": vectors.cpu()}, cache)
    return vectors


def description_head(evidence):
    """Use the leading source fields as a second semantic view of the same product."""
    return " | ".join(evidence.split(" | ")[:2])[:310]


def query_vectors(torch, tok, decoder, evidence, center, use_views=False):
    full = normalize(torch, embed(torch, tok, decoder, evidence) - center)
    if not use_views:
        return full
    heads = [description_head(item) for item in evidence]
    concise = normalize(torch, embed(torch, tok, decoder, heads) - center)
    return normalize(torch, 0.55 * concise + 0.45 * full)


def metrics(torch, tok, decoder, rows, codes, index, center, domain, use_views=False):
    started = monotonic()
    decoder.eval()
    with torch.no_grad():
        queries = torch.cat([
            query_vectors(torch, tok, decoder, [row["evidence"] for row in rows[i:i + 24]], center, use_views)
            for i in range(0, len(rows), 24)
        ])
        scores = queries @ index.T
    restricted = scores[:, domain]
    predictions = []
    correct = Counter()
    reach = Counter()
    for row, values, selected in zip(rows, scores, restricted, strict=True):
        top = values.topk(40).indices.tolist()
        prediction = codes[domain[int(selected.argmax())]]
        target = row["brick"]
        rank = next((i for i, ix in enumerate(top, 1) if codes[ix] == target), None)
        hit = int(target == prediction)
        correct[row["locale"]] += hit
        for depth in (1, 5, 20, 40):
            reach[depth] += int(rank is not None and rank <= depth)
        predictions.append({**row, "prediction": prediction, "full_rank": rank,
                            "full_top": codes[top[0]], "full_top5": [codes[ix] for ix in top[:5]]})
    return {"n": len(rows), "correct": sum(correct.values()), "correct_by_language": dict(correct),
            "full_recall": dict(reach), "seconds": monotonic() - started, "predictions": predictions}


def main(args):
    started = monotonic()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Choose output inside the task sessions directory")
    output.mkdir(parents=True, exist_ok=True)
    torch, tok, model = setup(config["revision"])
    torch.manual_seed(config["seed"])
    rng = Random(config["seed"])
    tok.padding_side = "right"
    catalog = load_catalog()
    codes = sorted(catalog)
    code_indices = {code: ix for ix, code in enumerate(codes)}
    curriculum = read_tsv(config["training"])
    if "training_extra" in config:
        curriculum.extend(read_tsv(config["training_extra"]))
    train_rows = [(row["brick"], row[lang]) for row in curriculum if row["brick"] != ABSTAIN
                  for lang in ("en", "nl", "fr")]
    if "training_native" in config:
        native = read_tsv(config["training_native"])
        native_cases = [(row["brick"], row["evidence"]) for row in native if row["brick"] != ABSTAIN]
        train_rows.extend(native_cases * 2)
    by_brick = defaultdict(list)
    if config.get("balance_bricks"):
        for code, evidence in train_rows:
            by_brick[code].append(evidence)
    training_bricks = sorted(by_brick)
    use_views = config.get("use_views", False)
    domain = sorted({code_indices[code] for code, _ in train_rows})
    translated = []
    translation_order = []
    if config.get("training_translations"):
        allowed_segments = set(config.get("translation_segments", []))
        translations = read_tsv(config["training_translations"])
        translated = [(row["brick"], row["evidence"]) for row in translations
                      if not allowed_segments or row["segment"] in allowed_segments]
    rows = [row for row in read_tsv(config[args.split]) if row["brick"] != ABSTAIN]
    decoder = model.model.eval()
    if prototype_index := config.get("prototype_index"):
        stored = torch.load(TASK / prototype_index, map_location="cpu", weights_only=True)
        if stored["codes"] != codes:
            raise ValueError("The prototype index must use the pinned GPC codes in catalog order")
        device = next(decoder.parameters()).device
        center = stored["center"].to(device)
        index = stored["normalized_vectors"].to(device)
    else:
        vectors = catalog_index(torch, tok, decoder, catalog, codes, output, config["index_batch_size"])
        center = vectors.mean(dim=0)
        index = normalize(torch, vectors - center)
    baseline = metrics(torch, tok, decoder, rows, codes, index, center, domain, use_views)
    print(f"Pretrained retrieval: {baseline['correct']}/{baseline['n']} in domain; "
          f"full catalog hits {baseline['full_recall']}", flush=True)
    from peft import LoraConfig, PeftModel, get_peft_model
    incumbent = None
    if config.get("initial_adapter"):
        original = PeftModel.from_pretrained(decoder, TASK / config["initial_adapter"])
        incumbent = metrics(torch, tok, original, rows, codes, index, center, domain, use_views)
        print(f"Previous adapter: {incumbent['correct']}/{incumbent['n']} in domain; "
              f"full catalog hits {incumbent['full_recall']}", flush=True)
        decoder = original.unload()
    if args.adapter:
        decoder = PeftModel.from_pretrained(decoder, output / args.adapter)
    else:
        if args.split != "development":
            raise ValueError("Use the saved adapter for a frozen evaluation")
        if initial := config.get("initial_adapter"):
            decoder = PeftModel.from_pretrained(decoder, TASK / initial, is_trainable=True)
        else:
            decoder = get_peft_model(decoder, LoraConfig(r=8, lora_alpha=16,
                                     target_modules=["q_proj", "v_proj", "o_proj", "w1", "w2", "w3"]))
        if config.get("activation_checkpointing"):
            decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW((p for p in decoder.parameters() if p.requires_grad), lr=config["lr"])
        decoder.train()
        n_translated = config.get("translations_per_batch", 0)
        if n_translated and config.get("translation_without_replacement"):
            translation_order = rng.sample(translated, len(translated))
            if n_translated * config["steps"] > len(translation_order):
                raise ValueError("Training needs more unique translated rows than the selected curriculum contains")
        for step in range(config["steps"]):
            batch_size = config["batch_size"] - n_translated
            if training_bricks:
                batch = [(code, rng.choice(by_brick[code]))
                         for code in rng.sample(training_bricks, batch_size)]
            else:
                batch = rng.sample(train_rows, batch_size)
            if translation_order:
                start = step * n_translated
                batch += translation_order[start:start + n_translated]
            elif n_translated:
                batch += rng.sample(translated, n_translated)
            evidence = [text for _, text in batch]
            if config.get("single_view_training"):
                if step % 2:
                    evidence = [description_head(item) for item in evidence]
                queries = query_vectors(torch, tok, decoder, evidence, center)
            else:
                queries = query_vectors(torch, tok, decoder, evidence, center, use_views)
            candidates = set(domain) | set(rng.sample(range(len(codes)), 128))
            candidates.update(code_indices[code] for code, _ in batch)
            if config.get("hard_negatives"):
                with torch.no_grad():
                    nearby = (queries.detach() @ index.T).topk(config["hard_negatives"]).indices
                candidates.update(nearby.flatten().tolist())
            candidates = sorted(candidates)
            labels = torch.tensor([candidates.index(code_indices[code]) for code, _ in batch], device="cuda")
            loss = torch.nn.functional.cross_entropy((queries @ index[candidates].T) * 25, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in decoder.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) in config.get("save_steps", ()):
                decoder.save_pretrained(output / f"adapter-step-{step + 1}")
            if (step + 1) % 20 == 0:
                print(f"Step {step + 1}: loss {loss.item():.3f}", flush=True)
        decoder.save_pretrained(output / "adapter")
    challenger = metrics(torch, tok, decoder, rows, codes, index, center, domain, use_views)
    print(f"Adapted retrieval: {challenger['correct']}/{challenger['n']} in domain; "
          f"full catalog hits {challenger['full_recall']}", flush=True)
    result = {"split": args.split, "catalog_bricks": len(codes), "baseline": baseline, "challenger": challenger,
              "model": config["model"], "revision": config["revision"], "seconds_total": monotonic() - started,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seed": config["seed"],
              "dataset_sha256": {key: digest(TASK / config[key]) for key in ("training", "training_extra", "training_native", "training_translations", args.split) if key in config}}
    if prototype_index:
        result["prototype_index_sha256"] = digest(TASK / prototype_index)
    if incumbent is not None:
        result["incumbent"] = incumbent
    if translation_order:
        consumed = translation_order[:n_translated * config["steps"]]
        result["localized_training"] = {"examples": len(consumed),
                                        "bricks": len({code for code, _ in consumed})}
    (output / f"{args.split}-paired.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="development", choices=("development", "confirmation"))
    parser.add_argument("--adapter")
    main(parser.parse_args())
