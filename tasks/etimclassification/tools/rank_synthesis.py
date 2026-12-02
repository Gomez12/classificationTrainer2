"""Generate realistic product evidence for catalog-only compact class training."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from random import Random
import re
from time import monotonic

from runtime.decisions import compact, label
from runtime.model import ChoiceModel, verify_model_files
from tools.augment import LOCALES, generated_product
from tools.prepare_cases import ARTIFACTS, read_rows, write_rows
from tools.retrieval_session import checksum, read_json, save_json


def authored_rows(spec, catalogs):
    with open(spec["path"], newline="", encoding="utf-8") as stream:
        if checksum(spec["path"]) != spec["sha256"]:
            raise ValueError("The independent authored panel changed")
        for row in csv.DictReader(stream, delimiter="\t"):
            cls = catalogs[row["version"]]["Class"][row["class_id"]]
            expected = json.loads(row.pop("features"))
            if unsupported := row.get("unsupported"):
                values = set(json.loads(unsupported))
                if values - cls["features"].keys() or values & expected.keys():
                    raise ValueError(f"Invalid unsupported feature: {row['id']}")
                row["unsupported"] = sorted(values)
            for code, value in expected.items():
                feature = cls["features"][code]
                kind = catalogs[row["version"]]["Feature"][code]["type"]
                correct_type = ({"Numeric": type(value) in (float, int),
                                 "Range": isinstance(value, list) and len(value) == 2
                                 and all(type(bound) in (float, int) for bound in value) and value[0] <= value[1],
                                 "Logical": type(value) is bool,
                                 "Alphanumeric": value in feature["values"]}.get(kind, False))
                if not correct_type:
                    raise ValueError(f"Invalid authored feature: {row['id']} {code}")
            yield {**row, "source": "Independent authored synthetic", "group_id": "rank-authored:" + row["id"],
                   "catalog_group": cls["group"], "features_expected": expected}


def samples(filename, excluded, rng, limit):
    groups = defaultdict(list)
    if checksum(ARTIFACTS / filename["path"]) != filename["sha256"]:
        raise ValueError("The catalog-only source changed")
    for row in read_rows(filename["path"]):
        code = row["class_id"]
        if row["kind"] == "class" and row["source"] == "IXF-derived synthetic" and code not in excluded:
            groups[code].append(row)
    families = defaultdict(list)
    for group in groups.values():
        row = rng.choice(group)
        families[row["catalog_group"]].append(row)
    for family in families.values():
        rng.shuffle(family)
    ordered = []
    while families:
        for key in list(families):
            ordered.append(families[key].pop())
            if not families[key]:
                del families[key]
    return ordered[:limit]


def generate(config, catalogs, held_out):
    rng = Random(config["seed"])
    training = samples(config["source"], {row["class_id"] for row in held_out},
                       rng, config["limit"])
    model_ref = config["models"][0]
    verify_model_files(model_ref["download_path"], model_ref["files"])
    model = ChoiceModel(model_ref["download_path"])
    items, rejections = [], Counter()
    output = config["id"] + ".jsonl"
    start = monotonic()
    batch_size = config["batch_size"]
    for offset in range(0, len(training), batch_size):
        batch = training[offset:offset + batch_size]
        records, prompts = [], []
        for index, row in enumerate(batch, offset):
            locale = ("de", "de", "de", "en", "nl", "fr")[index % 6]
            catalog = catalogs[row["version"]]
            cls = catalog["Class"][row["class_id"]]
            caption = label(cls, "en")
            group = catalog["Group"].get(cls["group"])
            peer = next((candidate for candidate in row["options"] if candidate != row["class_id"]
                         and catalog["Class"][candidate]["group"] == cls["group"]), None)
            contrast = label(catalog["Class"][peer], "en") if peer else "the assembled system"
            records.append((row, locale, caption, peer))
            prompts.append(model.encode(
                f"Write one fictional industrial wholesaler entry in {LOCALES[locale]}. "
                "Give a short realistic article title, then a pipe character, then one or two full sentences "
                "about the item sold, its application and relevant distinguishing construction. "
                "If the category denotes an accessory or spare part, describe the part sold and what it fits. "
                "Never substitute a related complete device for that part. Avoid inventing a brand or model number. "
                "Return only one line.\n"
                f"Exact product category: {caption}\n"
                f"Official local name: {label(cls, locale)}\n"
                f"Product family: {label(group, 'en') if group else ''}\n"
                f"Related class to distinguish: {contrast}"
            ))
        for (row, locale, caption, peer), response in zip(
            records, model.generate_answers(prompts, max_new_tokens=95), strict=True
        ):
            title, bar, description = response.partition("|")
            title = generated_product(title) if len(title.split()) >= 3 else title.strip(' *"`')
            description = description.strip(' *"`')
            evidence = " | ".join((title, description))
            if not bar or not title or len(title) > 135 or len(description.split()) < 8:
                rejections["format"] += 1
                continue
            if re.search(r'https?://|<\||[A-Z]{2}\d{5,}|\bETIM\b|\b(?:let.s|we need|should be|fictional)\b', evidence, re.I):
                rejections["control_text"] += 1
                continue
            if len(compact(title)) < 4 or compact(title) == compact(description):
                rejections["duplicate_or_empty"] += 1
                continue
            items.append({**{key: row[key] for key in ("id", "class_id", "version", "group_id", "catalog_group")},
                          "locale": locale, "evidence": evidence[:600], "catalog_caption": caption,
                          "related_class": peer, "source": "IXF realistic listing synthetic",
                          "source_menu": row["options"]})
        if offset % (batch_size * 5) == 0 or offset + batch_size >= len(training):
            write_rows(output, items)
            print(f"Processed {min(offset + batch_size, len(training))}/{len(training)}. Accepted {len(items)}.",
                  flush=True)
    result = {"requested": len(training), "cases": len(items), "groups": len({row["group_id"] for row in items}),
              "families": len({row["catalog_group"] for row in items}), "dropped": rejections,
              "locales": Counter(row["locale"] for row in items), "seconds": monotonic() - start,
              "sha256": checksum(ARTIFACTS / output)}
    save_json(ARTIFACTS / f'{config["id"]}-summary.json', result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    held_out = list(authored_rows(config["authored"], catalogs))
    name = config["session"] + "-authored.jsonl"
    write_rows(name, held_out)
    print("Independent authored confirmation", len(held_out), checksum(ARTIFACTS / name), flush=True)
    generate(config, catalogs, held_out)


if __name__ == "__main__":
    main()
