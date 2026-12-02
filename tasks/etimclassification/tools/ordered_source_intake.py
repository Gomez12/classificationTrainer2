"""Extract traceable product groups from explicitly fingerprinted catalog documents."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from runtime.decisions import compact
from runtime.infer import source_records
from tools.prepare_cases import ARTIFACTS, write_rows
from tools.retrieval_session import checksum, read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    output = {}
    sources = []
    start = monotonic()
    for source in cfg["sources"]:
        path = Path(source["path"])
        if not path.is_relative_to("input/DirtyInputData") or checksum(path) != source["sha256"]:
            raise ValueError("The recorded native document changed")
        rows = []
        for row in source_records(path):
            if not row.get("product_id") or not any(compact(text) for text in row["evidence"].values()):
                continue
            rows.append({**row, "format": path.suffix.lower(), "source_key": source["name"]})
        identifiers = {row["product_id"] for row in rows}
        groups = {row["group_id"] for row in rows}
        locales = Counter(locale for row in rows for locale, text in row["evidence"].items() if text)
        sources.append({"source_key": source["name"], "source_sha256": source["sha256"],
                        "coverage": len(rows), "ids": len(identifiers), "groups": len(groups),
                        "locales": locales, "with_gtin": sum(bool(r.get("gtin")) for r in rows)})
        output[source["name"]] = rows
        print(sources[-1], flush=True)
    groups = len({(row["source_key"], row["group_id"]) for rows in output.values() for row in rows})
    name = f'{cfg["id"]}.jsonl'
    write_rows(name, (row for rows in output.values() for row in rows))
    report = {"path": name, "sha256": checksum(ARTIFACTS / name), "sources": sources, "groups": groups,
              "seconds": monotonic() - start}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', report)


if __name__ == "__main__":
    main()
