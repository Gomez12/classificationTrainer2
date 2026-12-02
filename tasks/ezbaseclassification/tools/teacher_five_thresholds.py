"""Compare incumbent and fitted abstention thresholds on frozen score boards."""

import argparse
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import assess_gaps, measured_gaps
from teacher_wide_order_stability import pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    scorebook = read_json(ROOT / config["scores"])
    if scorebook["width"] != 200 or scorebook["adapters"] != config["expected_adapters"]:
        raise ValueError("Score book does not match the declared model configurations")
    measurements = {}
    count = 0
    for name in config["cohorts"]:
        primary = scorebook["panels"][name]["cases"]
        alternate = scorebook["panels"][name + "-alternate"]["cases"]
        count += len(primary)
        current = {}
        for arm in config["arms"]:
            cases = pair(primary, alternate, arm, 0.5)
            gaps = list(measured_gaps(cases, "combined"))
            current[arm] = [
                {"class_margin": class_margin, "review_margin": review_margin,
                 **assess_gaps(gaps, (0.0, class_margin, review_margin))}
                for class_margin, review_margin in config["settings"]
            ]
        measurements[name] = current
    elapsed = perf_counter() - started
    write_json(ROOT / config["output"], {"cohorts": measurements, "paired_cases": count, "seconds": elapsed,
        "paired_cases_per_minute": count * 60 / elapsed, "candidate_width": 200})


if __name__ == "__main__":
    main()
