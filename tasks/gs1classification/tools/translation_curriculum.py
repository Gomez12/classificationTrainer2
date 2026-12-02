"""Match official Benelux titles to unchanged normative GPC 2026-11 definitions."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

from catalog import TASK, load_catalog

sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from diy_profile import load_diy, normalized, same_scope


def build(output, definitions=False):
    catalog = load_catalog()
    profile = load_diy()
    records = []
    counts = Counter()
    for code, local in profile["bricks"].items():
        if code not in catalog or not same_scope(local, catalog[code]):
            continue
        for locale in ("nl", "fr"):
            title = local[f"title_{locale}"]
            if title and normalized(title) != normalized(local["title_en"]):
                inclusion = local[f"includes_{locale}"] if definitions else ""
                if definitions and not inclusion:
                    continue
                evidence = f"{title}. {inclusion}" if inclusion else title
                records.append({"brick": code, "locale": locale, "evidence": evidence,
                                "segment": catalog[code]["path"][0][1]})
                counts[locale, normalized(evidence)] += 1
    rows = [row for row in records if counts[row["locale"], normalized(row["evidence"])] == 1]
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("brick", "locale", "evidence", "segment"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--definitions", action="store_true")
    args = parser.parse_args()
    rows = build(args.output, args.definitions)
    print(f"{len(rows)} unique localized examples for {len({row['brick'] for row in rows})} bricks")
