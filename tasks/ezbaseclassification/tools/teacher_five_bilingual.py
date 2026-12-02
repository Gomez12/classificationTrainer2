"""Compare locally generated and bilingual product-name retrieval views."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH
from teacher_wide_type_retrieval import product_term


def supplement(baseline, proposals, keep):
    ranked = list(dict.fromkeys(path for round_items in zip(*proposals, strict=True)
                                for path in round_items if path is not None))
    return list(dict.fromkeys(baseline[:keep] + ranked + baseline))[:WIDTH]


def query_paths(search, query, locale):
    paths = [path for path, _ in search.retrieve(query, 80, locale)] if query else []
    return paths + [None] * (80 - len(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    ref = config["models"][0]
    model = SemanticModel(ROOT / ref["download_path"], ref, device="cuda")
    model.model.eval()
    output = ROOT / config["directory"]
    report = {}
    for name, relative in config["panels"].items():
        cohort = read_json(ROOT / relative)
        metrics, boards, cases = defaultdict(Counter), defaultdict(list), []
        for row in cohort:
            locale = catalog.language(row["language"])
            second = "en" if locale != "en" else "nl-NL"
            original = row["paths"]
            phrases = {tag: product_term(model, row["evidence"], tag) for tag in (locale, second)}
            local = query_paths(search, phrases[locale], locale)
            translated = query_paths(search, phrases[second], second)
            methods = {"baseline": original,
                       "local": supplement(original, [local], config["protected_prefix"]),
                       "bilingual": supplement(original, [local, translated], config["protected_prefix"])}
            expected = row["expected"]
            ranks = {}
            for method, menu in methods.items():
                if len(menu) != WIDTH or len(set(menu)) != WIDTH:
                    raise ValueError("Expected 200 distinct catalog paths")
                boards[method].append({**row, "paths": menu})
                if expected:
                    rank = menu.index(expected) + 1 if expected in menu else None
                    ranks[method] = rank
                    metrics[method].update(eligible=1, available=rank is not None, top_20=rank is not None and rank <= 20,
                                           gained=rank is not None and expected not in original,
                                           lost=rank is None and expected in original)
            if expected:
                cases.append({"id": row["id"], "family": row.get("family") or expected.rsplit("/", 1)[0],
                              "expected": expected, "ranks": ranks, "queries": phrases})
        artifacts = {}
        for method, rows in boards.items():
            path = output / f"{name}-{method}.json"
            write_json(path, rows)
            artifacts[method] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        report[name] = {"cases": cases, "groups": len({row["family"] for row in cases}),
                        "grouped_panel_rows": len(cohort), "metrics": metrics, "artifacts": artifacts}
    seconds = perf_counter() - started
    total = sum(len(value["cases"]) for value in report.values())
    write_json(output / "results.json", {"width": WIDTH, "panels": report, "seconds": seconds,
               "paired_cases": total, "paired_cases_per_minute": total * 60 / seconds,
               "peak_gpu_bytes": model.torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
