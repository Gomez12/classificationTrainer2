"""Measure a narrow corroboration gate for otherwise withheld model choices."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import OPTION_SYMBOLS, assert_inputs
from hill_rank_margin import load_arm
from teacher import CATALOG, FOLDER, RELEASE, update_current


def corroborate(sample, result, resolver, product, minimum_gap):
    if (result["prediction"] or result["answer"] not in OPTION_SYMBOLS[:len(result["menu"])]
            or result["gap"] is None or result["gap"] < minimum_gap):
        return result
    raw = result["menu"][OPTION_SYMBOLS.index(result["answer"])]
    supplied = product(sample.get("source", "fixture"), sample["id"], sample["id"], None,
                       sample["evidence"], sample["language"])
    if resolver.choose(supplied) == raw:
        return {**result, "prediction": raw, "title_corroborated": True}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.direct_title import DirectTitle
    from runtime.ingest import Product

    resolver = DirectTitle(Catalog(CATALOG))
    outcomes = {}
    final_trace = FOLDER / f"{config['id']}.jsonl"
    with final_trace.open("x", encoding="utf-8") as stream:
        for label, data in config["cohorts"].items():
            panel = {row["id"]: row for row in normalized_rows(data["panel"])}
            original = [row for trace in data["traces"] for row in load_arm(trace)]
            if len({row["id"] for row in original}) != len(original):
                raise ValueError("Corroboration may only compare each product once")
            pairs, examples = [], []
            for row in original:
                sample = panel[row["id"]]
                if row["expected"] != sample["expected"] or row["group"] != sample["group"]:
                    raise ValueError("The frozen source and model trace refer to different products")
                candidate = corroborate(sample, row, resolver, Product, config["minimum_gap"])
                pairs.append((row, candidate))
                if candidate is not row:
                    examples.append({"id": row["id"], "gap": row["gap"], "expected": row["expected"],
                                     "candidate": candidate["prediction"], "evidence": sample["evidence"]})
                stream.write(json.dumps({"scope": label, "original": row, "candidate": candidate},
                                        ensure_ascii=False) + "\n")
            outcomes[label] = {"original": summarize(original),
                               "candidate": summarize(row[1] for row in pairs),
                               "paired": paired_measures(pairs), "examples": examples}
    output = FOLDER / f"{config['id']}.json"
    receipt = {"outcomes": outcomes, "minimum_gap": config["minimum_gap"],
               "trace": {"path": final_trace.relative_to(ROOT).as_posix(), "sha256": digest(final_trace)},
               "seconds": monotonic() - started}
    write_json(output, receipt)
    update_current(phase="Audited independent catalog-title corroboration of model decisions",
                   scores={label: {arm: row[arm] for arm in ("original", "candidate")} for label, row in outcomes.items()},
                   hill_metrics={"corroborated decisions": sum(len(r["examples"]) for r in outcomes.values())},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
