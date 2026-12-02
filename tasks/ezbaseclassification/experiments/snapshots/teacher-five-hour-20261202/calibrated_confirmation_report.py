"""Evaluate the locked incumbent, threshold, and fitted routes from matched score boards."""
from collections import Counter
from pathlib import Path

from framework.methodology.state import digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_order_stability import pair

base = Path("assets/sessions/teacher-five-hour-20261202")
run = base / "36-calibrated-fit-confirmation"
lock_file = base / "32-distributed-thresholds/locked-confirmation.json"
lock = read_json(lock_file)
old = read_json(base / "14-native-frozen-confirmation/scores.json")
structured = read_json(run / "structured/scores.json")
new = read_json(run / "legacy/scores.json")
assert all(s["catalog"] == old["catalog"] and s["width"] == 200 for s in (new, structured))
assert old["adapters"]["reference"] == structured["adapters"]["reference"]
assert lock["checkpoint"] == new["adapters"]["reference"] == structured["adapters"]["step_192"]
cohorts = {"structured": (structured, "reference", structured, "step_192")}
cohorts.update({name: (old, "reference", new, "reference") for name in ("fresh", "physical", "supplier")})
measures, changes = {}, {}
total = 0
for name, (before, incumbent_arm, after, candidate_arm) in cohorts.items():
    baseline = pair(before["panels"][name]["cases"], before["panels"][name + "-alternate"]["cases"], incumbent_arm, 0.5)
    challenger = pair(after["panels"][name]["cases"], after["panels"][name + "-alternate"]["cases"], candidate_arm, 0.5)
    totals = {}
    for route, settings in lock["routes"].items():
        rows = challenger if route == "candidate" else baseline
        totals[route] = assess(rows, "combined", (0., settings["class_margin"], settings["review_margin"]))
    differences = []
    for lhs, rhs in zip(baseline, challenger, strict=True):
        keys = ("id", "paths", "expected")
        if any(lhs[key] != rhs[key] for key in keys):
            raise ValueError("Original saved predictions and fitted predictions were on different product menus")
        outcomes = {name: decision(rhs if name == "candidate" else lhs, **setting) for name, setting in lock["routes"].items()}
        if any(value != outcomes["incumbent"] for value in outcomes.values()):
            differences.append({"id": lhs["id"], "expected": lhs["expected"], "routes": outcomes})
    measures[name] = totals
    changes[name] = differences
    total += len(baseline)
overall = {route: sum((Counter(x[route]) for x in measures.values()), Counter()) for route in lock["routes"]}
gates = {route: all(v[route]["exact"] >= v["incumbent"]["exact"]
                    and v[route]["reviewed"] >= v["incumbent"]["reviewed"]
                    and v[route]["wrong"] <= v["incumbent"]["wrong"] for v in measures.values())
                and overall[route]["wrong"] < overall["incumbent"]["wrong"]
         for route in ("threshold_only", "candidate")}
seconds = sum(read_json(run / folder / "results.json")["seconds"] for folder in ("structured", "legacy"))
write_json(run / "results.json", {"paired_cases": total, "cached_baseline_cases": total - len(structured["panels"]["structured"]["cases"]),
  "cohorts": measures, "overall": overall, "per_cohort_gate": gates, "changes": changes,
  "lock_sha256": digest(lock_file), "seconds": seconds, "paired_cases_per_minute": total * 60 / seconds})
