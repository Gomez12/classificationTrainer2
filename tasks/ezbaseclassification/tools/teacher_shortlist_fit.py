"""Fit a bounded LFM3 LoRA adapter on protected-family-excluded catalog choices."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_shortlist_prompt import ABSTAIN, CHOICES, Catalog, SemanticModel, json_prompt


def training_rows(config, catalog):
    exclusions = read_json(ROOT / config["exclusions"])
    blocked = set(exclusions["family_ids"])
    blocked_leaves = set(exclusions["blocked_leaves"])
    for source in config["protected_panels"]:
        with (ROOT / source).open(encoding="utf-8", newline="") as stream:
            blocked.update(row["expected"].rsplit("/", 1)[0]
                           for row in csv.DictReader(stream, delimiter="\t") if row["expected"])
    training = read_json(ROOT / config["training_families"])
    allowed = set(training["family_ids"]) - blocked
    by_family = defaultdict(list)
    by_branch = defaultdict(deque)
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family in allowed and leaf not in blocked_leaves:
            by_family[family].append(leaf)

    rng = Random(config["seed"])
    families = sorted(by_family)
    rng.shuffle(families)
    for family in families:
        by_branch[family.split("/")[0]].append(family)
    branches = deque(sorted(by_branch))
    if len(families) < config["updates"]:
        raise ValueError("The allowed curriculum is too small")
    locales = ("nl-NL", "de", "en", "fr")
    fields = {
        "nl-NL": ("Productnaam", "Productgroep"),
        "de": ("Artikelbezeichnung", "Warengruppe"),
        "en": ("Article name", "Product group"),
        "fr": ("Désignation", "Famille de produits"),
    }
    reviews = {
        "nl-NL": "Artikeltype en uitvoering ontbreken.",
        "de": "Artikeltyp und Ausführung fehlen.",
        "en": "The type and variant of the item are unspecified.",
        "fr": "Le type et la variante du produit ne sont pas précisés.",
    }
    positives = 0
    for step in range(config["updates"]):
        branch = branches.popleft()
        family = by_branch[branch].popleft()
        if by_branch[branch]:
            branches.append(branch)
        sibling = by_family[family]
        leaf = rng.choice(sibling)
        language = locales[(step + step // 8) % len(locales)]
        captions = catalog.labels(leaf, language)
        name, group = fields[language]
        evidence = f"{name}: {captions[-1]} | {group}: {captions[-2]}"
        distractors = [item for item in sibling if item != leaf
                       and catalog.nodes[item][language] != captions[-1]]
        rng.shuffle(distractors)
        distractors = distractors[:3]
        while len(distractors) < 8:
            item = rng.choice(by_family[rng.choice(families)])
            if item != leaf and item not in distractors and catalog.nodes[item][language] != captions[-1]:
                distractors.append(item)
        rng.shuffle(distractors)
        if step % 8 == 7:
            menu, target = distractors, ABSTAIN
            if step % 16 == 15:
                evidence = f"{name}: {group} {step:05d} | {reviews[language]}"
        else:
            position = positives % 8
            menu = distractors[:7]
            menu.insert(position, leaf)
            target = CHOICES[position]
            positives += 1
        if leaf in blocked_leaves or any(item in blocked_leaves for item in menu):
            raise ValueError("A blocked catalog leaf entered the curriculum")
        yield {"family": family, "source_leaf": leaf, "language": language, "evidence": evidence,
               "menu": menu, "target": target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    from peft import LoraConfig, get_peft_model

    reference = config["models"][0]
    catalog = Catalog(ROOT / config["catalog"])
    curriculum = list(training_rows(config, catalog))
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    output = ROOT / config["output"]
    curriculum_path = output.with_name(output.stem + "-curriculum.json")
    write_json(curriculum_path, curriculum)
    started = perf_counter()
    model = SemanticModel(ROOT / reference["download_path"], reference, device=config["device"])
    torch = model.torch
    torch.manual_seed(config["seed"])
    model.model = get_peft_model(model.model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.model.train()
    trainable = [param for param in model.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    alphabet = CHOICES[:8] + ABSTAIN
    token_ids = [model.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in alphabet]
    token_groups = [model.tokens[letter] for letter in alphabet]
    losses = []
    checkpoints = []
    for step, row in enumerate(curriculum, 1):
        messages = json_prompt(instructions, row["evidence"], catalog, row["menu"], row["language"])
        inputs = model.encode(messages)
        target = alphabet.index(row["target"])
        optimizer.zero_grad(set_to_none=True)
        scores = model.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        options = torch.stack([scores[tokens].max() for tokens in token_groups]).unsqueeze(0)
        choice_target = torch.tensor([target], device=model.device)
        token_target = torch.tensor([token_ids[target]], device=model.device)
        loss = (torch.nn.functional.cross_entropy(options, choice_target)
                + 0.2 * torch.nn.functional.cross_entropy(scores.unsqueeze(0), token_target))
        if not torch.isfinite(loss):
            raise ArithmeticError(f"Nonfinite loss at update {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step in config["checkpoint_steps"]:
            folder = output.parent / f"{config['id']}-step-{step:03d}"
            model.model.save_pretrained(folder)
            torch.save(optimizer.state_dict(), folder / "optimizer.pt")
            descriptor = {"path": folder.relative_to(ROOT).as_posix(), "steps": step,
                          "files": {file.name: digest(file) for file in sorted(folder.iterdir()) if file.is_file()}}
            checkpoints.append(descriptor)
            print(f"Saved update {step} with recent mean loss {fmean(losses[-16:]):.4f}", flush=True)
            write_json(output, {"model": reference["id"], "steps": step, "checkpoints": checkpoints,
                                "training_rows": len(curriculum), "trainable_parameters": sum(p.numel() for p in trainable),
                                "curriculum": {"path": curriculum_path.relative_to(ROOT).as_posix(),
                                               "sha256": digest(curriculum_path)},
                                "languages": dict(Counter(item["language"] for item in curriculum[:step])),
                                "branches": len({item["family"].split("/")[0] for item in curriculum[:step]}),
                                "review_rows": sum(item["target"] == ABSTAIN for item in curriculum[:step]),
                                "losses": losses, "seconds": perf_counter() - started,
                                "peak_gpu_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
