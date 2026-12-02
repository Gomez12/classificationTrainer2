"""Freeze matched PDF title and exact-ID linked article evidence boards."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves
from teacher_wide_retrieval import candidate_policies

started = perf_counter()
base = Path("assets/sessions/teacher-five-hour-20261202")
run = base / "37-pdf-linked-classification"
join = base / "19-pdf-source-join"
native = join / "private-linked-evidence.json"
verified = read_json(join / "manual-classification-review.json")
if digest(native) != verified["source_sha256"]:
    raise ValueError("Source fingerprints differ from the Teacher reviewed manifest")
catalog_path = Path("references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz")
if digest(catalog_path) != verified["catalog_sha256"]:
    raise ValueError("The case label catalog differs")
catalog = Catalog(catalog_path)
lexical = ProductSearch(catalog)
indexed = {item["pdf"]["product_id"]: item for item in read_json(native)}
source = {"pdf": [], "linked": []}
ranks = []
for case in verified["known_products"]:
    if not case["source_group_held_out"]:
        continue
    record = indexed[case["product_id"]]
    code = sha256(f"LTS|{case['product_id']}".encode()).hexdigest()
    expected = case["expected"]
    positions = {}
    for mode, evidence in (("pdf", f"Name: {record['pdf']['title']}"), ("linked", record["evidence"])):
        order = [path for path, _ in lexical.retrieve(evidence, WIDTH, "de")]
        row = {"id": code, "source": "LTS paired PDF article evidence", "language": "de", "format": "PDF+BMEcat",
               "family": case["family"], "expected": expected, "evidence": evidence,
               "condition": "independently reviewed German PDF linkage", "proof": case["rationale"],
               "paths": add_reserves(order, sorted(catalog.leaves), Random(f"20261202537|{code}"))}
        row["paths"] = candidate_policies(row, catalog, lexical, 20261202537)["protected_fusion"]
        source[mode].append(row)
        positions[mode] = row["paths"].index(expected) + 1 if expected in row["paths"] else None
    ranks.append({"id": code, "expected": expected, "positions": positions})
for mode, rows in source.items():
    write_json(run / f"{mode}.json", rows)
elapsed = perf_counter() - started
write_json(run / "manifest.json", {"pairs": len(ranks), "families": len({row["family"] for row in source["pdf"]}),
    "requested_width": WIDTH, "top_200": {mode: sum(row["positions"][mode] is not None for row in ranks) for mode in source},
    "ranks": ranks, "seconds": elapsed, "pairs_per_minute": len(ranks) * 60 / elapsed,
    "artifacts": {mode: digest(run / f"{mode}.json") for mode in source},
    "source_sha256": digest(native), "review_sha256": digest(join / "manual-classification-review.json"),
    "population": "A purposive, manually verified original LTS lighting cohort. Additional same-family variants were kept together."})
