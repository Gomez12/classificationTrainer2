"""Order fresh families and leaves before repeating training shapes."""

from collections import Counter, defaultdict, deque
from hashlib import sha256


def sample_priority(seed, identity):
    return sha256(f"{seed}|{identity}".encode()).digest()


def breadth_order(rows, seed, events, blocked, limit, review_fraction):
    if not 0 <= review_fraction < 1:
        raise ValueError("The review fraction must be in [0, 1)")
    used = {row["id"] for row in events}
    positives = [row for row in events if row.get("expected") and row.get("answer") != "X"]
    per_family = Counter(row["group"] for row in positives)
    per_leaf = Counter(row["expected"] for row in positives)
    prior_families, prior_leaves = set(per_family), set(per_leaf)
    pools = defaultdict(lambda: defaultdict(deque))
    pool_families, pool_leaves = set(), set()
    ranked = []
    pool_rows = 0
    for row in rows:
        pool_rows += 1
        if row["group"] in blocked or (row["expected"] and row["expected"].rpartition("/")[0] != row["group"]):
            raise ValueError("A protected or unrelated category entered the training schedule")
        pool_families.add(row["group"])
        if row["expected"]:
            pool_leaves.add(row["expected"])
        if row["id"] not in used:
            ranked.append((sample_priority(seed, row["id"]), row))
    controls = deque()
    seen_control_families = {row["group"] for row in events if not row.get("expected")}
    alternate_controls = deque()
    for priority, row in sorted(ranked, key=lambda item: item[0]):
        group, leaf = row["group"], row["expected"]
        if leaf:
            pools[group][leaf].append((priority, row))
        elif group in seen_control_families:
            alternate_controls.append(row)
        else:
            controls.append(row)
            seen_control_families.add(group)
    controls.extend(alternate_controls)

    def next_leaf(group):
        return min(pools[group], key=lambda leaf: (per_leaf[leaf], pools[group][leaf][0][0]))

    next_by_family = {group: next_leaf(group) for group in pools}
    roots = Counter()
    formats = Counter()
    languages = Counter()
    schedule = []
    n_controls = 0

    def family_priority(group):
        leaf = next_by_family[group]
        rank, row = pools[group][leaf][0]
        root = group.partition("/")[0]
        balance = roots[root] + formats[row["format"]] / 3 + languages[row["fixture_language"]] / 3
        return (bool(per_family[group]), per_leaf[leaf], balance, per_family[group], rank)

    while next_by_family and len(schedule) < limit:
        if controls and n_controls + 1 <= (len(schedule) + 1) * review_fraction:
            schedule.append(controls.popleft())
            n_controls += 1
            continue
        group = min(next_by_family, key=family_priority)
        leaf = next_by_family[group]
        _, row = pools[group][leaf].popleft()
        schedule.append(row)
        roots[group.partition("/")[0]] += 1
        formats[row["format"]] += 1
        languages[row["fixture_language"]] += 1
        per_family[group] += 1
        per_leaf[leaf] += 1
        if not pools[group][leaf]:
            del pools[group][leaf]
        if pools[group]:
            next_by_family[group] = next_leaf(group)
        else:
            del next_by_family[group]
    return schedule, {
        "pool_rows": pool_rows,
        "pool_families": len(pool_families), "pool_leaves": len(pool_leaves),
        "prior_positive_families": len(prior_families), "prior_positive_leaves": len(prior_leaves),
        "planned_examples": len(schedule), "planned_new_families": len(set(per_family) - prior_families),
        "planned_new_leaves": len(set(per_leaf) - prior_leaves), "planned_review_controls": n_controls,
    }


def actual_breadth(previous, events):
    inherited = [row for row in previous if row.get("expected") and row.get("answer") != "X"]
    current = [row for row in events if row.get("expected") and row.get("answer") != "X"]
    old_families, old_leaves = ({row[key] for row in inherited} for key in ("group", "expected"))
    families, leaves = ({row[key] for row in current} for key in ("group", "expected"))
    return {
        "positive_families_this_run": len(families), "positive_leaves_this_run": len(leaves),
        "new_positive_families": len(families - old_families), "new_positive_leaves": len(leaves - old_leaves),
        "positive_families_total": len(families | old_families), "positive_leaves_total": len(leaves | old_leaves),
        "review_examples_this_run": len(events) - len(current),
    }
