"""Keep exact same-manufacturer article identities together across supplier locales."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, update_current


def dutch_records(receipt, source):
    if not fold(receipt["supplier"]).startswith("ifm electronic"):
        raise ValueError("Dutch source belongs to a different manufacturer")
    anchor = receipt["reference"]
    records = {}
    for row in normalized_rows(receipt["matched_records"]):
        ident = row["product_id"]
        if row["source"] != source:
            continue
        if ident in records:
            raise ValueError("Repeated Dutch manufacturer article identity")
        records[ident] = {"source": anchor, "location": row["reference_location"],
                          "evidence": row["reference_evidence"]}
    if len(records) != receipt["ids_present_in_every_source"]:
        raise ValueError("The Dutch identity panel does not reproduce the verified article count")
    return records


def group_records(dutch, bilingual):
    locale_presence, title_mentions = Counter(), Counter()
    rows = []
    for ident in sorted(dutch.keys() | bilingual.keys()):
        locales = dict(bilingual.get(ident, {}))
        if ident in dutch:
            locales["nl"] = dutch[ident]
        key = "+".join(sorted(locales))
        locale_presence[key] += 1
        token = re.compile(rf"(?<!\w){re.escape(ident)}(?!\w)", re.IGNORECASE)
        for locale, source in locales.items():
            has_id = any(token.search(name) for name in captions(source["evidence"]))
            title_mentions[locale] += has_id
        group = sha256(f"ifm electronic|{ident}".encode()).hexdigest()
        rows.append({"product_id": ident, "source_group_sha256": group, "locales": locales})
    return rows, locale_presence, title_mentions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    nl = read_json(ROOT / config["dutch"]["path"])
    de_en = read_json(ROOT / config["bilingual"]["path"])
    dutch = dutch_records(nl, config["dutch_source"])
    bilingual = {}
    for record in normalized_rows(de_en["matched_identity_rows"]):
        ident = record["product_id"]
        if ident in bilingual or set(record["locales"]) != {"de", "en"}:
            raise ValueError("Repeated or missing German and English anchor records")
        bilingual[ident] = record["locales"]
    rows, presence, titles = group_records(dutch, bilingual)
    result = FOLDER / f"{config['id']}.json"
    proof = persist(result.with_suffix(".jsonl.gz"), rows)
    write_json(result, {"groups": proof, "locale_presence": presence, "title_repeats_exact_order_code": titles,
                        "dutch_only": len(dutch.keys() - bilingual.keys()), "not_in_dutch": len(bilingual.keys() - dutch.keys()),
                        "anchor_ids": {"Dutch": len(dutch), "German and English": len(bilingual)},
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Reconciled exact ifm product groups across German, English and Dutch",
                   hill_metrics=dict(presence), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
