"""Small task-independent metric primitives."""

from math import sqrt


def rate(numerator, denominator):
    if not 0 <= numerator <= denominator:
        raise ValueError("Rate counts are inconsistent")
    if not denominator:
        return {"count": 0, "n": 0, "rate": None, "wilson95": None}
    p = numerator / denominator
    z = 1.959963984540054
    scale = 1 + z * z / denominator
    center = (p + z * z / (2 * denominator)) / scale
    radius = z * sqrt((p * (1 - p) + z * z / (4 * denominator)) / denominator) / scale
    return {"count": numerator, "n": denominator, "rate": p,
            "wilson95": [max(0.0, center - radius), min(1.0, center + radius)]}


def pareto(rows, maximize, minimize):
    def dominates(left, right):
        differences = [left[key] - right[key] for key in maximize]
        differences.extend(right[key] - left[key] for key in minimize)
        return all(delta >= 0 for delta in differences) and any(delta > 0 for delta in differences)

    return [row for row in rows if not any(dominates(other, row) for other in rows)]
