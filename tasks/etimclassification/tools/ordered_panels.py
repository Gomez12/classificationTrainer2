"""Freeze new matched ETIM groups in the existing product scope."""

import argparse
from collections import Counter
from random import Random

from runtime.decisions import compact
from tools.prepare_cases import ARTIFACTS, balanced, supplier_pool, write_rows
from tools.rank_synthesis import authored_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    used = [r for spec in cfg["exclude"] for r in checked_rows(spec)]
    existing = checked_rows(cfg["previous_review"])
    covered_families = {r["catalog_group"] for r in existing}
    groups = {r["group_id"] for r in used}
    texts = {compact(r["evidence"]) for r in used if r.get("evidence")}
    authored = list(authored_rows(cfg["authored"], catalogs))
    if groups & {r["group_id"] for r in authored} or any(compact(r["evidence"]) in texts for r in authored):
        raise ValueError("The authored panel overlaps previous examples")
    pool, _ = supplier_pool(catalogs)
    rng = Random(cfg["seed"])
    rng.shuffle(pool)
    unique = {}
    for row in pool:
        group = row["group_id"]
        if (group not in groups and row["catalog_group"] in covered_families
                and row["split"] in {"development", "confirmation"}
                and compact(row["evidence"]) not in texts):
            unique.setdefault(group, row)
    audit = balanced((r for r in unique.values() if r["features"]), cfg["audit_draw"], 1, cfg["seed"])
    audited_groups = {r["group_id"] for r in audit}
    provisional = balanced((r for group, r in unique.items() if group not in audited_groups),
                           cfg["provisional_count"], 1, cfg["seed"])
    panels = {}
    for key, rows in (("authored", authored), ("audit-draw", audit), ("provisional", provisional)):
        name = f'{cfg["session"]}-{key}.jsonl'
        if (ARTIFACTS / name).exists():
            raise FileExistsError(name)
        write_rows(name, rows)
        panels[key] = {"path": name, "sha256": checksum(ARTIFACTS / name), "cases": len(rows),
                       "families": len({r["catalog_group"] for r in rows}),
                       "locales": Counter(r["locale"] for r in rows), "versions": Counter(r["version"] for r in rows)}
        print(key, panels[key], flush=True)
    save_json(ARTIFACTS / (cfg["id"] + ".json"), panels)


if __name__ == "__main__":
    main()
