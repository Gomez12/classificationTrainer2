"""Compare deterministic candidate menus using one immutable small model and frozen product evidence."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from scale import CATALOG, GOLDEN_MANIFEST, build_training, export_products, freeze_golden, read_golden
from teacher import FOLDER, PROGRESS, RELEASE, RELEASE_HASH, update_current

PROMPT = Path(__file__).resolve().parents[1] / "experiments/instructions/select-catalog-option.md"
LETTERS = "ABCDEFGH"
WIDTH = 8


def load_runtime():
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The measured runtime and model reference changed")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import RoleRetrieval
    from runtime.supplier_input import iter_file_products
    catalog = Catalog(CATALOG)
    lexical = ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    return catalog, lexical, role, iter_file_products


def choices(lexical, role, product, policy):
    main = [leaf for leaf, _ in lexical.retrieve(product.evidence, WIDTH, product.language)]
    if policy == "lexical":
        return main
    if policy != "complementary":
        raise ValueError(f"Unknown retrieval policy: {policy}")
    alternate = [leaf for leaf, _ in role.rank(product.evidence, product.language)]
    selected = list(dict.fromkeys(main[:4] + [leaf for leaf in alternate if leaf not in main[:4]][:4] + main))
    return selected[:WIDTH]


def prompt(product, catalog, menu, instruction, *, symbols=LETTERS, unknown_choice_locales=()):
    options = {}
    if len(menu) > len(symbols):
        raise ValueError("The candidate list exceeds the available option symbols")
    for letter, leaf in zip(symbols, menu):
        tag = catalog.language(product.language if product.language != "und" else "nl-NL", leaf)
        names = catalog.labels(leaf, tag)
        label = " > ".join(names[1:])
        if product.language == "und" and unknown_choice_locales:
            alternatives = dict.fromkeys(catalog.nodes[leaf][locale] for locale in unknown_choice_locales
                                         if locale in catalog.nodes[leaf] and catalog.nodes[leaf][locale] != names[-1])
            label = " | ".join([label, *alternatives])
        options[letter] = label
    body = json.dumps({"article": product.evidence, "choices": options}, ensure_ascii=False)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": instruction}, {"role": "user", "content": body}]


def predict(model, catalog, product, menu, instruction, threshold):
    if not menu:
        return None, 0.0, None, None
    scores, seconds = model.choose(prompt(product, catalog, menu, instruction), len(menu))
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    answer = ordered[0]
    gap = scores[answer] - scores[ordered[1]]
    path = menu[LETTERS.index(answer)] if answer in LETTERS and gap >= threshold else None
    return path, seconds, gap, answer


def summarize(rows):
    counts = Counter()
    timings = []
    for row in rows:
        expected, prediction = row["expected"], row["prediction"]
        counts["records"] += 1
        counts["issued"] += bool(prediction)
        counts["eligible"] += bool(expected)
        counts["correct"] += bool(expected and prediction == expected)
        counts["wrong"] += bool(expected and prediction and prediction != expected)
        counts["eligible_candidate"] += bool(expected and expected in row["menu"])
        counts["controls"] += not expected
        counts["reviewed"] += not expected and not prediction
        counts["first_option_top"] += row["answer"] == "A"
        counts["exact_at_1"] += bool(expected and row["menu"] and row["menu"][0] == expected)
        timings.append(row["seconds"])
    return {**counts, "median_seconds": round(median(timings), 3) if timings else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    progress = read_json(PROGRESS)
    if digest(PROMPT) != config["instructions_sha256"]:
        raise ValueError("The registered evaluation prompt differs")
    update_current(phase="Preparing the five-format Golden Synthetic dataset and catalog curriculum")
    catalog, lexical, role, read_file = load_runtime()
    cases = read_golden(catalog)
    products = export_products(cases, read_file)
    freeze_golden(cases, products)
    scaled = build_training(catalog, cases, progress["synthetic_target"])
    update_current(dataset=scaled, golden=read_json(GOLDEN_MANIFEST),
                   phase="Loading the permitted LFM3 checkpoint for the matched development experiment")

    from runtime.semantic import SemanticModel

    model_ref = progress["model"]
    model = SemanticModel(ROOT / model_ref["download_path"], model_ref)
    instructions = PROMPT.read_text()
    trace = FOLDER / "baseline.jsonl"
    scores = defaultdict(list)
    completed = 0
    started = perf_counter()
    with trace.open("x", encoding="utf-8") as output:
        for case in cases:
            if case["split"] != "development":
                continue
            product = products[case["id"]]
            if product.language.split("-")[0] != case["language"].split("-")[0]:
                raise ValueError("Fixture lost its declared input language")
            for policy in config["policies"]:
                menu = choices(lexical, role, product, policy)
                predicted, seconds, gap, answer = predict(model, catalog, product, menu, instructions, config["threshold"])
                row = {**{key: case[key] for key in ("id", "group", "expected", "language", "format")},
                       "policy": policy, "prediction": predicted, "menu": menu, "seconds": seconds,
                       "gap": gap, "answer": answer, "evidence_sha256": sha256(product.evidence.encode()).hexdigest()}
                scores[policy].append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed += 1
            output.flush()
            if completed % 4 == 0:
                update_current(scores={"Golden Synthetic development": {key: summarize(value) for key, value in scores.items()}},
                               phase=f"Measured {completed} matched Golden Synthetic development articles")
    receipt = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    report = {"Golden Synthetic development": {key: summarize(value) for key, value in scores.items()}}
    write_json(FOLDER / "baseline-result.json", {"scores": report, "trace": receipt, "device": model.device,
                                                "pairs": completed, "evaluation_seconds": round(perf_counter() - started, 3)})
    update_current(scores=report, diagnostics=receipt, device=model.device,
                   phase="Completed the matched baseline and retained every development outcome")


if __name__ == "__main__":
    main()
