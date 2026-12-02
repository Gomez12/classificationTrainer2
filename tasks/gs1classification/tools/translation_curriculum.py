"""Match official Benelux titles to unchanged normative GPC 2026-11 definitions."""

from collections import Counter
import csv
from pathlib import Path
import sys

from catalog import TASK, load_catalog

sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))
from diy_profile import load_diy, normalized, same_scope


def build(output):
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
                records.append({"brick": code, "locale": locale, "evidence": title,
                                "segment": catalog[code]["path"][0][1]})
                counts[locale, normalized(title)] += 1
    rows = [row for row in records if counts[row["locale"], normalized(row["evidence"])] == 1]
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("brick", "locale", "evidence", "segment"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    rows = build(destination)
    print(f"{len(rows)} unique localized titles for {len({row['brick'] for row in rows})} bricks")
