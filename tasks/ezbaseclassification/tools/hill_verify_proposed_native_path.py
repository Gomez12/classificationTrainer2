"""Verify one previously issued catalog path against the delivered native article."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, load_components, model_scores
from teacher import FOLDER, PROGRESS, RELEASE, update_current


INSTRUCTION = (
    "Independently verify the proposed exact product class. Use the supplied product's own type, "
    "function and variant, and read every level of the proposed hierarchy. Names of components, "
    "mounting locations, and compatible products do not identify what is sold. A similarly worded "
    "class from a different application is insufficient. Output A if the actual article supports "
    "this exact class; output X if it conflicts, is too general, or the decisive evidence is missing."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    checkpoint = verify_checkpoint(config["adapter"])
    cases = list(normalized_rows(config["panel"]))
    verify_panel_exposure({case["id"]: case for case in cases}, checkpoint)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    _, _, model = load_components(progress, adapter=checkpoint.as_posix(), device="cpu")
    model.torch.set_num_threads(config["cpu_threads"])
    pairs, details = [], []
    for case in cases:
        if monotonic() >= stop:
            raise TimeoutError("Verification ended before the complete frozen panel")
        issued = case["prediction"]
        if not issued or issued not in case["menu"] or issued not in catalog.nodes:
            raise ValueError("The verifier requires an actual previously offered and issued option")
        locale = case["choice_locale"]
        labels = catalog.labels(issued, catalog.language("nl-NL" if locale == "und" else locale, issued))
        body = json.dumps({"article": case["evidence"], "choices": {"A": " > ".join(labels)}}, ensure_ascii=False)
        messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": body}]
        scores, elapsed = model_scores(model, [model.encode(messages)], [[issued]])
        gap = scores[0]["X"] - scores[0]["A"]
        prediction = None if gap >= config["rejection_margin"] else issued
        pairs.append((case, {**case, "prediction": prediction}))
        details.append({"id": case["id"], "source": case["diagnostic_source"], "expected": case["expected"],
                        "issued": issued, "verification_gap": gap, "prediction": prediction,
                        "evidence": case["evidence"], "proposed_labels": labels, "verification_seconds": elapsed})
        if len(pairs) % 8 == 0:
            update_current(phase=f"Verified {len(pairs)}/{len(cases)} issued native paths", device="cpu")
    output = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "panel": config["panel"], "results": details,
              "baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
              "paired": paired_measures(pairs), "rejection_margin": config["rejection_margin"],
              "groups": len({case["group"] for case in cases}), "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Compared independent verification of {len(pairs)} issued native paths",
                   scores={"Issued source path verification": {key: report[key] for key in ("baseline", "challenger")}},
                   hill_metrics={"matched groups": report["groups"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
