"""Fit a small ventilation role model to measured operating characteristics."""

import argparse
from collections import Counter
from math import log

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from runtime.hrv import CODES, MEASUREMENTS, observations, profile_log_odds
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def observations_without_power(evidence):
    fields = evidence.split(" | ")[3:]
    flows, efficiency = [[float(match[1].replace(",", ".")) for field in fields
                          if (match := MEASUREMENTS[index].fullmatch(field))] for index in (0, 2)]
    airflow, heat = max(flows, default=0), min(efficiency, default=0)
    if airflow > 0 and 0 < heat <= 100:
        return log(airflow), heat
    return None


def examples(rows, measure):
    result = {}
    for row in rows:
        if values := measure(row["evidence"]):
            example = (values, row["class_id"] == "EC011286", row["parent_group"])
            if result.setdefault(row["group_id"], example) != example:
                raise ValueError("The two language views disagree on measured fields")
    return list(result.values())


def fit(rows, strength):
    vectors, targets, families = zip(*rows, strict=True)
    values = torch.tensor(vectors, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    family_sizes = Counter(families)
    class_sizes = Counter(target for family, target in set(zip(families, targets, strict=True)))
    weights = torch.tensor([1 / (family_sizes[family] * class_sizes[target])
                            for target, family in zip(targets, families, strict=True)], dtype=torch.float64)
    center = (values * weights[:, None]).sum(dim=0) / weights.sum()
    scale = ((weights[:, None] * (values - center).square()).sum(dim=0) / weights.sum()).sqrt().clamp_min(1e-6)
    normalized = (values - center) / scale
    coefficients = torch.zeros(normalized.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients], max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        raw = coefficients[0] + normalized @ coefficients[1:]
        penalty = strength * coefficients[1:].square().sum()
        value = binary_cross_entropy_with_logits(raw, y, weight=weights, reduction="sum") / weights.sum() + penalty
        value.backward()
        return value

    optimizer.step(loss)
    with torch.no_grad():
        slopes = coefficients[1:] / scale
        return [float(coefficients[0] - slopes @ center), *slopes.tolist()]


def compare_panels(config, weights, measure):
    results = {}
    for spec in config:
        if checksum(spec["path"]) != spec["sha256"]:
            raise ValueError("Archived confirmation changed")
        report = read_json(spec["path"])
        if not report["complete"]:
            raise ValueError("Archived confirmation did not complete")
        for name in spec["panels"]:
            panel = report["panels"][name]
            strata = {}
            for row, current in zip(panel["rows"], panel["arms"][spec["arm"]]["outcomes"], strict=True):
                if row["class_id"] not in CODES:
                    continue
                evidence = row["evidence"]
                if values := measure(evidence):
                    kind = "complete_measurements" if observations(evidence) else "without_usable_wattage"
                    counts = strata.setdefault(kind, Counter(cases=0, reduced_profile=0, current=0))
                    expected_nonresidential = row["class_id"] == "EC011286"
                    counts.update(cases=1, reduced_profile=(profile_log_odds(values, weights) >= 0) == expected_nonresidential,
                                  current=current["class_id"] == row["class_id"])
            results[name] = strata
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    measure = observations_without_power if cfg.get("without_power") else observations
    rows = examples(checked_rows(cfg["training"]), measure)
    families = sorted({family for _, _, family in rows})
    scores = {}
    for strength in cfg["regularization"]:
        correct = {}
        for family in families:
            weights = fit([row for row in rows if row[2] != family], strength)
            trials = [(profile_log_odds(values, weights) >= 0) == target
                      for values, target, group in rows if group == family]
            correct[family] = sum(trials) / len(trials)
        scores[strength] = correct
    selected = max(scores, key=lambda strength: (sum(scores[strength].values()), strength))
    output = {"weights": fit(rows, selected), "regularization": selected, "products": len(rows),
              "families": len(families), "leave_family_out": scores}
    if panels := cfg.get("comparison"):
        output["comparison"] = compare_panels(panels, output["weights"], measure)
    save_json(ARTIFACTS / (cfg["id"] + ".json"), output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
