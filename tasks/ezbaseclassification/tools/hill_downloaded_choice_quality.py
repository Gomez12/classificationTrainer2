"""Compare a product-type confirmation instruction on reviewed supplier inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_department_collision_compare import score
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, conversation, load_components
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    checkpoint = verify_checkpoint(config["adapter"])
    cases = list(normalized_rows(config["panel"]))
    verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    leaves = set(catalog.leaves)
    locale_match = CatalogChoiceLocale(catalog)
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    policy = config["rank_margins"]
    baseline_instructions = PROMPT.read_text()
    challenger_instructions = baseline_instructions + "\n\n" + (ROOT / config["instruction_suffix"]).read_text()
    pairs, scopes = [], defaultdict(list)
    trace = FOLDER / f"{config['id']}.jsonl"
    with trace.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(cases):
            if monotonic() >= stop:
                break
            menu = row["menu"]
            if len(menu) > 8 or len(set(menu)) != len(menu) or set(menu) - leaves:
                raise ValueError("The frozen supplier case has invalid model choices")
            language = row["language"]
            if language == "und" and locale_match.match(row["evidence"]) == config["typed_choice_locale"]:
                language = config["typed_choice_locale"]

            def issued(instructions):
                messages = conversation({**row, "language": language}, menu, instructions, product_type, catalog,
                                        unknown_choice_locales=config["unknown_choice_locales"])
                return score(model, row, menu, messages, policy)

            if index % 2:
                challenger, baseline = issued(challenger_instructions), issued(baseline_instructions)
            else:
                baseline, challenger = issued(baseline_instructions), issued(challenger_instructions)
            pairs.append((baseline, challenger))
            scopes[row["scope_evidence"]].append((baseline, challenger))
            stream.write(json.dumps({"reference": baseline, "candidate": challenger, "scope": row["scope_evidence"],
                                     "source": row["source"], "rationale": row["rationale"]}, ensure_ascii=False) + "\n")
            stream.flush()
            if len(pairs) % 10 == 0:
                update_current(phase=f"Compared {len(pairs)} reviewed supplier product groups", device="cpu")
    if not pairs:
        raise TimeoutError("No matched supplier decisions completed")
    baseline = summarize(a for a, _ in pairs)
    challenger = summarize(b for _, b in pairs)
    path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "panel": config["panel"], "planned": len(cases),
              "baseline": baseline, "challenger": challenger, "paired": paired_measures(pairs),
              "by_scope": {scope: {"baseline": summarize(a for a, _ in records), "challenger": summarize(b for _, b in records)}
                           for scope, records in scopes.items()},
              "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}, "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Measured {len(pairs)} matched product-type checks",
                   scores={"New downloaded supplier records": {"baseline": baseline, "challenger": challenger}},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
