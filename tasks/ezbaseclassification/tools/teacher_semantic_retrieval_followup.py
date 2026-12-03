"""Compare lexical and semantic recall at the selected shortlist width."""

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from framework.methodology.state import ROOT, read_json, write_json
from hill_semantic_family_index import representations
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, SemanticModel, WIDTH
from teacher_wide_retrieval import views
from teacher_wide_wording_holdout import candidates


def hybrid(lexical, semantic):
    scores = defaultdict(float)
    for weight, ranking in ((1.0, lexical), (0.5, semantic)):
        for rank, path in enumerate(ranking, 1):
            scores[path] += weight / (45 + rank)
    ordered = sorted(scores, key=lambda path: (-scores[path], path))
    return list(dict.fromkeys(lexical[:160] + ordered))[:WIDTH]


def main():
    started = perf_counter()
    task = ROOT / "tasks/ezbaseclassification"
    session = "teacher-breadth-first-2h-20261202"
    archive = task / "assets/sessions" / session
    configs = task / "experiments/configs"
    prefix = f"{session}-26-compare-cuda-semantic-recall"
    config = read_json(configs / f"{prefix}.json")
    wording_seed = read_json(configs / f"{session}-43-freeze-wording-transfer.json")["seed"]
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    leaves = sorted(catalog.leaves)
    reference = config["models"][0]
    model = SemanticModel(ROOT / reference["download_path"], reference, device="cuda")
    torch = model.torch
    with np.load(archive / f"{prefix}-catalog-vectors.npz") as index:
        paths = index["paths"]
        locales = index["locales"]
        middle = torch.from_numpy(index["middle"]).to(model.device)
        final = torch.from_numpy(index["final"]).to(model.device)
    blocks = {}
    for locale in config["locales"]:
        positions = np.flatnonzero(locales == locale)
        if len(positions) != len(leaves) or not np.array_equal(paths[positions], leaves):
            raise ValueError(f"Catalog vectors are misaligned for {locale}")
        blocks[locale] = slice(int(positions[0]), int(positions[-1]) + 1)

    panels = {
        name: read_json(archive / f"{prefix}-{name.replace(' ', '-')}-reference.json")
        for name in config["panels"]
    }
    panels["natural"] = read_json(archive / f"{session}-28-freeze-natural-confirmation.json")
    panels["rewritten"] = read_json(archive / f"{session}-43-freeze-wording-transfer-wording_original_order.json")
    results = {}
    paired = 0
    for panel, rows in panels.items():
        counts = defaultdict(Counter)
        changes = []
        for row in rows:
            expected = row["expected"]
            if not expected:
                continue
            lexical = (candidates(row, search, catalog, leaves, wording_seed)
                       if panel == "rewritten" else row["paths"])
            title, detail = views(row)
            combined = f"{title}. {detail}" if title and detail else row["evidence"]
            queries = [combined[:520], (title or combined)[:240], (detail or combined)[:520]]
            first, last = representations(model, queries, middle_layer=config["middle_layer"], max_tokens=96)
            query_middle = torch.from_numpy(first.T.copy()).to(model.device, dtype=torch.float16)
            query_final = torch.from_numpy(last.T.copy()).to(model.device, dtype=torch.float16)
            scores = ((middle @ query_middle + final @ query_final) * 0.5).float()
            global_scores = scores[:, 0].reshape(len(blocks), len(leaves)).amax(dim=0)
            tag = catalog.language(row["language"])
            block = blocks.get(tag, blocks["en"])
            combined_local = scores[block] @ scores.new_tensor([0.50, 0.25, 0.25])
            global_rank = [leaves[i] for i in global_scores.topk(WIDTH).indices.tolist()]
            local_rank = [leaves[i] for i in combined_local.topk(WIDTH).indices.tolist()]
            menus = {"lexical": lexical, "semantic_multilingual": global_rank,
                     "semantic_local": local_rank, "hybrid_multilingual": hybrid(lexical, global_rank),
                     "hybrid_local": hybrid(lexical, local_rank)}
            row_ranks = {}
            for arm, menu in menus.items():
                if len(menu) != WIDTH or len(set(menu)) != WIDTH:
                    raise ValueError(f"Invalid shortlist for {row['id']} in {arm}")
                offered = expected in menu
                row_ranks[arm] = menu.index(expected) + 1 if offered else None
                counts[arm].update(exact=offered, gained=offered and expected not in lexical,
                                   lost=not offered and expected in lexical)
            changes.append({"id": row["id"], "evidence": row["evidence"], "expected": expected,
                            "expected_label": catalog.labels(expected, "nl-NL")[-1], "ranks": row_ranks})
        paired += len(changes)
        results[panel] = {"eligible": len(changes), "counts": counts, "cases": changes}
        print(panel, len(changes), dict(counts), flush=True)
    elapsed = perf_counter() - started
    write_json(task / "assets/sessions/semantic-retrieval-followup-20261202/results.json",
               {"width": WIDTH, "model": reference["id"], "panels": results, "seconds": elapsed,
                "paired_cases": paired, "paired_cases_per_minute": 60 * paired / elapsed})


if __name__ == "__main__":
    main()
