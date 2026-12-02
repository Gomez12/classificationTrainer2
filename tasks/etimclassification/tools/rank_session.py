"""Evaluate compact ETIM candidate decisions across a 256-class search pool."""

import argparse
from pathlib import Path
from time import monotonic

from runtime.infer import compact_class_scores
from tools.compare_search import original_evidence
from tools.prepare_cases import ARTIFACTS, balanced, read_rows, supplier_pool, write_rows
from tools.retrieval_session import build_menus, checked_rows, checksum, judge_menus, model_inputs, read_json, save_json, stats


def freeze(config, catalogs):
    existing = ("protected.jsonl", "reviewed-real.jsonl", "etim-half-20261202-dev.jsonl",
                "etim-half-20261202-frozen.jsonl")
    if config.get("transfer_groups"):
        existing += (config["session"] + "-supplier-frozen.jsonl", config["session"] + "-extra-development.jsonl")
        split, suffix, count = "train", "transfer-supplier", config["transfer_groups"]
    elif config.get("development_groups"):
        existing += (config["session"] + "-supplier-frozen.jsonl",)
        split, suffix, count = "train", "extra-development", config["development_groups"]
    else:
        split, suffix, count = "confirmation", "supplier-frozen", config["freeze_cases"]
    occupied = {row["group_id"] for name in existing for row in read_rows(name)}
    pool, _ = supplier_pool(catalogs)
    eligible = (row for row in pool if row["split"] == split and row["group_id"] not in occupied)
    chosen = balanced(eligible, count, 1, config["seed"])
    name = config["session"] + "-" + suffix + ".jsonl"
    if (ARTIFACTS / name).exists():
        if checksum(ARTIFACTS / name) != config.get("reused_panel_sha256"):
            raise FileExistsError(name)
        print("Reused frozen supplier panel", name, flush=True)
        return
    write_rows(name, chosen)
    print(suffix, len(chosen), "groups", len({r["group_id"] for r in chosen}),
          "families", len({r["catalog_group"] for r in chosen}), checksum(ARTIFACTS / name), flush=True)


def chunk_scores(model, catalogs, rows, menu_key, chunk_size):
    cases = [(catalogs[row["version"]], row["version"], row["evidence"], row["locale"], row["menus"][menu_key])
             for row in rows]
    return compact_class_scores(model, cases, chunk_size)


def tournament(model, catalogs, rows, menu_key, chunk_size, final_size, priors):
    by_case = chunk_scores(model, catalogs, rows, menu_key, chunk_size)
    for prior in priors:
        arm = f"compact_{prior:g}"
        for row, scores in zip(rows, by_case, strict=True):
            menu = row["menus"][menu_key]
            rank = {code: n for n, code in enumerate(menu)}
            selected = sorted(scores, key=lambda code: -(scores[code] - prior * rank[code] / len(menu)))[:final_size]
            row["menus"][arm] = sorted(selected, key=rank.__getitem__)
        judge_menus(catalogs, model, rows, arm)
    return [f"compact_{prior:g}" for prior in priors]


def study(config, catalogs):
    rows = checked_rows(config["development"])
    model = model_inputs(config)
    started = monotonic()
    if all("options" in row for row in rows):
        for row in rows:
            row["evidence"] = original_evidence(row)
            row["menus"] = {"wide": row["options"], "baseline": row["options"][:64]}
    else:
        for row, menu in zip(rows, build_menus(config, catalogs, model, rows, ["wide"]), strict=True):
            row["menus"] = menu
    judge_menus(catalogs, model, rows, "baseline")
    arms = ["baseline"] + tournament(model, catalogs, rows, "wide", config["chunk_size"],
                                      config["final_size"], config["priors"])
    for arm in arms:
        for row in rows:
            row.setdefault("large_menu", row["menus"]["wide"])
        metrics = stats(rows, arm)
        metrics["exact_from_tail"] = sum(row["predictions"][arm] == row["class_id"]
                                         and row["class_id"] in row["large_menu"][64:] for row in rows)
        metrics["retained_from_tail"] = sum(row["class_id"] in row["menus"][arm]
                                            and row["class_id"] in row["large_menu"][64:] for row in rows)
        print(arm, {k:v for k,v in metrics.items() if k!="by_version"}, flush=True)
    save_json(ARTIFACTS / f'{config["id"]}.json', {
        "seconds": monotonic() - started, "rows": rows, "arms": arms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    if any(config.get(key) for key in ("freeze_cases", "development_groups", "transfer_groups")):
        freeze(config, catalogs)
    if config.get("transfer_authored"):
        from tools.rank_synthesis import authored_rows

        rows = list(authored_rows(config["transfer_authored"], catalogs))
        used_classes = {row["class_id"] for name in ("catalog-expanded-train.jsonl",
                        config["session"] + "-13-final-class-curriculum.jsonl",
                        config["session"] + "-authored.jsonl", "etim-half-20261202-authored.jsonl")
                        for row in read_rows(name)}
        if any(row["class_id"] in used_classes for row in rows):
            raise ValueError("Fresh transfer classes overlap the earlier training or authored cases")
        name = config["session"] + "-transfer-authored.jsonl"
        write_rows(name, rows)
        print("Fresh authored transfer", len(rows), checksum(ARTIFACTS / name), flush=True)
    if config.get("development"):
        study(config, catalogs)


if __name__ == "__main__":
    main()
