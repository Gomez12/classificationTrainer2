"""Generate supplemental multilingual product-shaped training cases from IXF classes."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
import re
from time import monotonic

from runtime.decisions import ClassSearch, compact, feature_options, label
from runtime.model import ChoiceModel, verify_model_files
from tools.prepare_cases import ARTIFACTS, balanced, classify_case, feature_case, read_rows, write_rows


LOCALES = {"de": "German", "nl": "Dutch", "fr": "French", "en": "English"}
CONTROL = re.compile(r"(?:[A-Z]{2}\d{5,}|https?://|<\||\betim\b)", re.I)


def generated_product(answer):
    result = answer.strip(' *"`')
    result = re.sub(r"^(?:\*\*)?(?:Product|Artikel|Produit|Produkt|Désignation|Title|Titel)\s*:\s*\**\s*",
                    "", result, flags=re.I)
    if len(result.split()) < 3 or len(result) > 240 or CONTROL.search(result):
        return ""
    return result



def feature_trials(row, catalogs, rng):
    catalog = catalogs[row["version"]]
    cls = catalog["Class"][row["class_id"]]
    locale = row["locale"]
    valid = [(code, spec, catalog["Feature"][code]) for code, spec in cls["features"].items()
             if code in catalog["Feature"] and label(catalog["Feature"][code], locale)]
    if not valid:
        return []
    widest = max(valid, key=lambda item: len(item[1]["values"]))
    chosen = rng.choice(valid)
    selected = [widest, chosen] if widest != chosen and len(widest[1]["values"]) >= 8 else [chosen]
    trials = []
    unrelated = {"de": "Nur Zubehör", "nl": "Alleen het accessoire", "fr": "Accessoire uniquement", "en": "Accessory only"}
    for code, spec, entry in selected:
        kind, name = entry["type"], label(entry, locale)
        symbols = catalog["Unit"].get(spec["unit"], {}).get("symbols", {})
        unit = next(iter(symbols.values()), "")
        if kind == "Alphanumeric":
            values = [code for code in spec["values"] if code in catalog["Value"]
                      and label(catalog["Value"][code], locale)]
            if not values:
                continue
            value = rng.choice(values)
            rendered = label(catalog["Value"][value], locale)
        elif kind == "Logical":
            value = rng.choice([True, False])
            rendered = {"de": ("Ja", "Nein"), "nl": ("Ja", "Nee"), "fr": ("Oui", "Non"),
                        "en": ("Yes", "No")}[locale][not value]
        elif kind == "Numeric":
            value = rng.randint(2, 120)
            rendered = f"{value} {unit}".strip()
        elif kind == "Range":
            start = rng.randint(2, 50)
            value = [start, start + rng.randint(1, 20)]
            rendered = f"{value[0]}–{value[1]} {unit}".strip()
        else:
            continue
        evidence = f'{row["evidence"]} | {name}: {rendered}'
        if unit and kind in {"Numeric", "Range"}:
            evidence += f" | {unrelated[locale]}: {rng.randint(125, 400)} {unit}"
        options = feature_options(catalog, spec, kind, evidence, locale)
        if value not in [answer for answer, _ in options]:
            continue
        trials.append(feature_case({**row, "evidence": evidence}, catalog, code, value, options.copy(), rng))
        if rng.random() < .28:
            blank = f'{row["evidence"]} | {unrelated[locale]}: {name}: {rendered}'
            trials.append(feature_case({**row, "evidence": blank}, catalog, code, None, options.copy(), rng))
    return trials

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text())
    rng = Random(config["seed"])
    start = monotonic()
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    training = read_rows("train.jsonl")
    if any(row["split"] != "train" or row["source"] != "IXF-derived synthetic" for row in training):
        raise ValueError("Only approved training groups may generate paraphrases")
    eligible = balanced((row for row in training if row["kind"] == "class"), config["limit"], 1,
                        config["seed"])
    reference = config["models"][0]
    model_path = Path("../..") / reference["download_path"]
    verify_model_files(model_path, reference["files"])
    model = ChoiceModel(model_path)
    search = ClassSearch(catalogs, [])
    decisions = []
    generations = []
    for offset in range(0, len(eligible), 24):
        batch = eligible[offset:offset + 24]
        locales = [("de", "de", "nl", "fr", "en")[(offset + index) % 5] for index in range(len(batch))]
        prompts = []
        for row, locale in zip(batch, locales, strict=True):
            cls = catalogs[row["version"]]["Class"][row["class_id"]]
            description = label(cls, "en")
            sample = label(cls, locale)
            group = catalogs[row["version"]]["Group"].get(cls["group"])
            context = label(group, "en") if group else ""
            prompts.append(model.encode(
                f"Write a plausible supplier product title in {LOCALES[locale]} for a single item "
                "of the stated product type. Use natural technical catalog language. "
                "Preserve whether the item is a complete product, accessory, or replacement part. "
                "Return only the title, with no Markdown or invented brand.\n"
                f"Product type: {description}\nOfficial local term if available: {sample}\nDomain: {context}"
            ))
        texts = model.generate_answers(prompts, 36)
        for row, locale, text in zip(batch, locales, texts, strict=True):
            caption = generated_product(text)
            if not caption:
                continue
            cls = catalogs[row["version"]]["Class"][row["class_id"]]
            if compact(caption) == compact(label(cls, locale)):
                continue
            augmented = {**row, "locale": locale, "evidence": caption,
                         "source": "IXF paraphrase synthetic"}
            decision = classify_case(augmented, catalogs, search, rng, train=True)
            if decision:
                decisions.append(decision)
                decisions.extend(feature_trials(augmented, catalogs, rng))
                generations.append({"group_id": row["group_id"], "class_id": row["class_id"],
                                    "version": row["version"], "locale": locale, "caption": caption,
                                    "source_caption": label(cls, "en")})
        if (offset // 24) % 5 == 0:
            print(f"Generated {len(decisions)}/{offset+len(batch)} decisions", flush=True)
    rng.shuffle(decisions)
    name = config["id"]
    write_rows(name + "-generated.jsonl", generations)
    write_rows(name + "-cases.jsonl", decisions)
    with (ARTIFACTS / (name + "-cases.jsonl")).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    result = {"groups": len({row["group_id"] for row in decisions}),
              "families": len({row["catalog_group"] for row in decisions}),
              "decisions": len(decisions), "locales": Counter(row["locale"] for row in decisions),
              "seconds": monotonic() - start, "sha256": checksum,
              "kinds": Counter(row["kind"] for row in decisions),
              "max_feature_choices": max((len(row["options"]) for row in decisions if row["kind"] == "feature"),
                                         default=0)}
    (ARTIFACTS / (name + "-summary.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
