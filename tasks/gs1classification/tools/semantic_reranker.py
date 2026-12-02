"""Train a semantic verifier to rerank candidates retrieved from the full GPC catalog."""

import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from random import Random
from time import monotonic

from catalog import TASK, load_catalog
from semantic import ABSTAIN, ASSETS, digest, read_tsv, setup
from semantic_retrieval import description_head, normalize, query_vectors


def brick_scores(tok, model, evidence, menu, catalog):
    messages = []
    for code in menu:
        if code == ABSTAIN:
            question = "Is the source missing the specific type or intended use of the item sold?"
        else:
            brick = catalog[code]
            aliases = brick.get("localized_titles", "")
            question = (f"Candidate: {brick['title']}{aliases}\nIncluded: {brick['includes'][:260]}\n"
                        f"Excluded: {brick['excludes'][:170]}\nIs this the correct GPC brick for the item sold?")
        messages.append([
            {"role": "system", "content": "Judge whether the proposed GPC brick describes the exact "
             "trade item sold based on the supplied evidence. Consider whether it is a complete product, "
             "a replacement part, or a consumable. Answer Yes or No."},
            {"role": "user", "content": f"Evidence: {evidence[:750]}\n\n{question}"},
        ])
    prompts = [tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for message in messages]
    inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(next(model.parameters()).device)
    answers = [tok.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    if any(len(tokens) != 1 for tokens in answers):
        raise ValueError("Expected single-token Yes and No answers")
    scores = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return scores[:, answers[0][0]] - scores[:, answers[1][0]]


def retrieve(torch, tok, model, stored, rows, depth, use_views=False, batch_size=16,
             include_gold_similarity=False):
    from peft import PeftModel
    decoder = PeftModel.from_pretrained(model.model, stored.parent / "adapter")
    decoder.eval()
    tok.padding_side = "right"
    data = torch.load(stored, weights_only=True)
    vectors = data["vectors"].to(next(decoder.parameters()).device)
    center = vectors.mean(dim=0)
    index = normalize(torch, vectors - center)
    codes = data["codes"]
    code_indices = {code: i for i, code in enumerate(codes)}
    output = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            query = query_vectors(torch, tok, decoder, [r["evidence"] for r in batch], center, use_views)
            all_scores = query @ index.T
            scores, indices = all_scores.topk(depth, dim=-1)
            for batch_index, (row, ranking, similarities) in enumerate(
                zip(batch, indices.tolist(), scores.tolist(), strict=True)
            ):
                result = {**row, "menu": [codes[ix] for ix in ranking],
                          "similarities": similarities}
                if include_gold_similarity and row["brick"] != ABSTAIN:
                    result["gold_similarity"] = float(all_scores[batch_index, code_indices[row["brick"]]])
                output.append(result)
    decoder.unload()
    tok.padding_side = "left"
    return output


def scores_in_chunks(torch, tok, model, evidence, menu, catalog, batch_size=None):
    size = batch_size or (16 if next(model.parameters()).device.type == "cuda" else 4)
    return torch.cat([brick_scores(tok, model, evidence, menu[start:start + size], catalog)
                      for start in range(0, len(menu), size)])


def add_localized_titles(catalog):
    sys.path.insert(0, str(TASK / "assets/python/source-readers"))
    sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
    from diy_profile import load_diy, same_scope
    for code, row in load_diy()["bricks"].items():
        if code in catalog and same_scope(row, catalog[code]):
            catalog[code]["localized_titles"] = f" (NL: {row['title_nl']}; FR: {row['title_fr']})"


def evaluate(torch, tok, model, rows, catalog, weight):
    started = monotonic()
    model.eval()
    predictions = []
    counts = Counter(correct=0, retrieval_top1=0, reach=0, abstained=0, correctly_abstained=0)
    with torch.inference_mode():
        for row in rows:
            menu = [*row["menu"], ABSTAIN]
            scores = scores_in_chunks(torch, tok, model, row["evidence"], menu, catalog)
            scores = scores - scores.mean()
            prior = torch.tensor(row["similarities"], device=scores.device)
            prior = prior - prior.mean()
            scores[:-1] += weight * prior
            i = int(scores.argmax())
            prediction = menu[i]
            gold = row["brick"]
            counts["correct"] += prediction == gold
            counts["retrieval_top1"] += row["menu"][0] == gold
            counts["reach"] += gold in row["menu"]
            counts["abstained"] += prediction == ABSTAIN
            counts["correctly_abstained"] += prediction == gold == ABSTAIN
            scores = scores.tolist()
            second = max(score for j, score in enumerate(scores) if j != i)
            predictions.append({**row, "prediction": prediction, "margin": scores[i] - second})
    return {"n": len(rows), **dict(counts), "seconds": monotonic() - started, "predictions": predictions}


def main(args):
    started = monotonic()
    config = json.loads(args.config.read_text())
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Choose output inside the task sessions directory")
    output.mkdir(parents=True, exist_ok=True)
    torch, tok, model = setup(config["revision"], device=config.get("device", "cuda"))
    torch.manual_seed(config["seed"])
    rng = Random(config["seed"])
    catalog = load_catalog()
    if config.get("localized_titles"):
        add_localized_titles(catalog)
    rows = read_tsv(config[args.split])
    stored = TASK / config["catalog_index"]
    retrieval_options = {"use_views": config.get("use_views", False),
                         "batch_size": config.get("retrieval_batch_size", 16)}
    panels = retrieve(torch, tok, model, stored, rows, config["depth"], **retrieval_options)
    baseline = evaluate(torch, tok, model, panels, catalog, config["rerank_weight"])
    print(f"Retrieval top 1: {baseline['retrieval_top1']}/{baseline['n']}; "
          f"pretrained verifier: {baseline['correct']}/{baseline['n']}; shortlist reach: {baseline['reach']}",
          flush=True)
    if args.baseline_only:
        receipt = {"split": args.split, "model": config["model"], "revision": config["revision"],
                   "baseline": baseline, "seconds_total": monotonic() - started,
                   "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                   "dataset_sha256": {args.split: digest(TASK / config[args.split])}}
        (output / f"{args.split}-base-only.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return
    from peft import LoraConfig, PeftModel, get_peft_model
    if args.adapter:
        model = PeftModel.from_pretrained(model, output / args.adapter)
    else:
        if args.split != "development":
            raise ValueError("Use a saved adapter for confirmation")
        training = []
        for key in ("training", "training_extra"):
            if config.get(key):
                training.extend(read_tsv(config[key]))
        examples = [{"brick": row["brick"], "evidence": row[locale]} for row in training
                    for locale in ("en", "nl", "fr")]
        if config.get("training_native"):
            examples.extend(read_tsv(config["training_native"]))
        if config.get("abstention_curriculum"):
            examples.extend(read_tsv(config["abstention_curriculum"]))
        if not examples:
            raise ValueError("Provide at least one reranker training example")
        examples = retrieve(torch, tok, model, stored, examples, config["depth"],
                            include_gold_similarity=config.get("train_with_retrieval_prior", False),
                            **retrieval_options)
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16,
            target_modules=["q_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        ))
        if config.get("activation_checkpointing"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["lr"])
        model.train()
        for step in range(config["steps"]):
            if step % len(examples) == 0:
                rng.shuffle(examples)
            row = examples[step % len(examples)]
            gold = row["brick"]
            hard = [code for code in row["menu"] if code != gold]
            random_negatives = hard[2:]
            if config.get("train_with_sibling_negative") and gold != ABSTAIN:
                gold_class = catalog[gold]["path"][2][0]
                sibling = next((code for code in random_negatives
                                if catalog[code]["path"][2][0] == gold_class), None)
            else:
                sibling = None
            if sibling is None:
                extra = rng.sample(random_negatives, 2)
            else:
                extra = [sibling, rng.choice([code for code in random_negatives if code != sibling])]
            menu = [gold, *hard[:2], *extra]
            if gold != ABSTAIN:
                menu.append(ABSTAIN)
            rng.shuffle(menu)
            evidence = row["evidence"]
            if config.get("use_views") and step % 2:
                evidence = description_head(evidence)
            scores = brick_scores(tok, model, evidence, menu, catalog)
            training_scores = scores
            if config.get("train_with_retrieval_prior"):
                similarities = dict(zip(row["menu"], row["similarities"], strict=True))
                if gold != ABSTAIN:
                    similarities[gold] = row["gold_similarity"]
                center = sum(row["similarities"]) / len(row["similarities"])
                offsets = scores.new_tensor([
                    0.0 if code == ABSTAIN else similarities[code] - center for code in menu
                ])
                training_scores = scores + config["rerank_weight"] * offsets
            loss = torch.nn.functional.cross_entropy(training_scores[None, :],
                                                     torch.tensor([menu.index(gold)], device=scores.device))
            if binary_weight := config.get("binary_weight"):
                binary_labels = torch.zeros_like(scores)
                binary_labels[menu.index(gold)] = 1
                loss = loss + binary_weight * torch.nn.functional.binary_cross_entropy_with_logits(scores, binary_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) in config.get("save_steps", []):
                model.save_pretrained(output / f"adapter-step-{step + 1}")
            if (step + 1) % 40 == 0:
                print(f"Step {step + 1}: loss {loss.item():.3f}", flush=True)
        model.save_pretrained(output / "adapter")
    challenger = evaluate(torch, tok, model, panels, catalog, config["rerank_weight"])
    print(f"Adapted verifier: {challenger['correct']}/{challenger['n']}", flush=True)
    result = {"split": args.split, "baseline": baseline, "challenger": challenger,
              "model": config["model"], "revision": config["revision"], "seconds_total": monotonic() - started,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "seed": config["seed"],
              "dataset_sha256": {key: digest(TASK / config[key])
                                 for key in ("training", "training_extra", "training_native",
                                             "abstention_curriculum", args.split) if key in config}}
    (output / f"{args.split}-paired.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="development", choices=("development", "confirmation", "supplier"))
    parser.add_argument("--adapter")
    parser.add_argument("--baseline-only", action="store_true")
    main(parser.parse_args())
