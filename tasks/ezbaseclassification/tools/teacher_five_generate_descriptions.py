"""Generate varied training-only product text from disjoint EZ-base families."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import terms
from teacher_five_guard import training_exclusions
from teacher_wide_breadth_dataset import balanced, priority, unique_paths
from teacher_wide_numeric import Catalog, SemanticModel


LANGUAGES = {"en": "English", "nl-NL": "Dutch", "de": "German", "fr": "French"}
NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")
GENERIC = frozenset({"type", "model", "und", "and", "avec", "zonder", "sans", "piece", "stuk", "stuck"})
SYSTEM = (
    "Write one realistic supplier product description for the explicitly sold item in the given catalog brief. "
    "Use only the requested language. Write one sentence with 12 to 28 words. Name the actual type and describe its "
    "specified distinguishing features. Keep materials, type codes, standards, dimensions and whether an item is "
    "complete, an accessory or a spare part. Leave unspecified details out. Do not add a brand, exact price or "
    "product number. Rephrase the whole caption as a normal product statement. Return only the description."
)


def rows(catalog, config):
    excluded, blocked_leaves = training_exclusions(config)
    by_family = defaultdict(list)
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family not in excluded and leaf not in blocked_leaves:
            by_family[family].append(leaf)
    unique = unique_paths(catalog)
    ordered = balanced(by_family, config["seed"])
    languages = tuple(LANGUAGES)
    count = 0
    for family in ordered:
        locale = languages[count % len(languages)]
        alternatives = sorted((leaf for leaf in by_family[family] if leaf in unique[locale]),
                              key=lambda leaf: priority(config["seed"], leaf))
        if not alternatives:
            continue
        leaf = alternatives[0]
        labels = catalog.labels(leaf, locale)
        count += 1
        yield {"id": f"natural-catalog-{count:04d}", "family": family, "source_leaf": leaf, "language": locale,
               "hierarchy": labels, "origin": "model_synthetic", "source": "catalog-grounded synthetic prose"}


def generation(model, batch):
    tokenizer = model.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    messages = [
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"Language: {LANGUAGES[row['language']]}\n"
          f"Catalog context: {' / '.join(row['hierarchy'][:-1])}\n"
          f"Sold item: {row['hierarchy'][-1]}"}] for row in batch
    ]
    rendered = [tokenizer.apply_chat_template(item, tokenize=False, add_generation_prompt=True,
                 enable_thinking=False) for item in messages]
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt", padding=True).to(model.device)
    with model.torch.inference_mode():
        completion = model.model.generate(**inputs, max_new_tokens=64, do_sample=False, use_cache=True,
                                          pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(completion[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def validate(row, text):
    text = text.strip().strip('"').strip()
    words = terms(text)
    title = row["hierarchy"][-1]
    label = terms(title)
    if "\n" in text or not 9 <= len(words) <= 45 or any(symbol in text for symbol in ("<", ">", "|")):
        return None, "wrong shape"
    known_numbers = set(NUMBERS.findall(" ".join(row["hierarchy"])))
    actual_numbers = set(NUMBERS.findall(text))
    if not set(NUMBERS.findall(title)) <= actual_numbers or actual_numbers - known_numbers:
        return None, "numeric qualifiers differ"
    if len(label) >= 2 and any(words[index:index + len(label)] == label for index in range(len(words) - len(label) + 1)):
        return None, "caption copied"
    qualifier = title.partition(", ")[2]
    stems = [word[:4] for word in terms(qualifier) if len(word) >= 4 and word not in GENERIC]
    if stems and not all(any(word.startswith(stem) for word in words) for stem in stems):
        return None, "missing explicit qualifier"
    return text, "accepted automatically for Teacher review"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    end = datetime.fromisoformat(config["stop_at"])
    output = ROOT / config["directory"]
    catalog = Catalog(ROOT / config["catalog"])
    intended = list(rows(catalog, config))[:config["maximum_groups"]]
    ref = config["model"]
    model = SemanticModel(ROOT / ref["download_path"], ref, device="cuda")
    model.model.eval()
    accepted, rejected = [], Counter()
    width = config["batch_size"]
    count = 0
    for first in range(0, len(intended), width):
        if datetime.now(timezone.utc) >= end:
            break
        batch = intended[first:first + width]
        for row, proposed in zip(batch, generation(model, batch), strict=True):
            text, reason = validate(row, proposed)
            if text:
                accepted.append({**row, "evidence": text})
            else:
                rejected[reason] += 1
            count += 1
        if count % 64 == 0:
            print(f"Generated {count} descriptions; {len(accepted)} ready for review", flush=True)
    write_json(output / "review-queue.json", accepted)
    elapsed = perf_counter() - started
    write_json(output / "results.json", {"proposed_groups": count, "accepted_for_review": len(accepted),
        "rejected": rejected, "languages": Counter(row["language"] for row in accepted),
        "branches": len({row["family"].split("/")[0] for row in accepted}), "seconds": elapsed,
        "examples_per_minute": (count * 60 / elapsed), "queue_sha256": digest(output / "review-queue.json"),
        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated()})
    if not count:
        raise TimeoutError("No generation batch completed")


if __name__ == "__main__":
    main()
