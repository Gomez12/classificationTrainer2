"""Order fresh families and leaves before repeating training shapes."""

from collections import Counter, defaultdict, deque
from hashlib import sha256


def sample_priority(seed, identity):
    return sha256(f"{seed}|{identity}".encode()).digest()


def is_native(row):
    return row.get("training_variant") == "native caption corroborated"


def breadth_order(rows, seed, events, blocked, limit, review_fraction, native_fraction=None):
    if not 0 <= review_fraction < 1 or (native_fraction is not None and
                                        not 0 <= native_fraction < 1 - review_fraction):
        raise ValueError("Review and native fractions must leave room for synthetic positive examples")
    used = {row["id"] for row in events}
    positives = [row for row in events if row.get("expected") and row.get("answer") != "X"]
    per_family = Counter(row["group"] for row in positives)
    per_leaf = Counter(row["expected"] for row in positives)
    prior_families, prior_leaves = set(per_family), set(per_leaf)
    pools = {native: defaultdict(lambda: defaultdict(deque)) for native in (False, True)}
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
            native = native_fraction is not None and is_native(row)
            pools[native][group][leaf].append((priority, row))
        elif group in seen_control_families:
            alternate_controls.append(row)
        else:
            controls.append(row)
            seen_control_families.add(group)
    controls.extend(alternate_controls)

    def next_leaf(groups, group):
        return min(groups[group], key=lambda leaf: (per_leaf[leaf], groups[group][leaf][0][0]))

    next_by_family = {native: {group: next_leaf(groups, group) for group in groups}
                      for native, groups in pools.items()}
    roots = Counter()
    formats = Counter()
    languages = Counter()
    schedule = []
    n_controls = 0
    n_native = 0

    def family_priority(group, pool, leaders):
        leaf = leaders[group]
        rank, row = pool[group][leaf][0]
        root = group.partition("/")[0]
        balance = roots[root] + formats[row["format"]] / 3 + languages[row["fixture_language"]] / 3
        return (bool(per_family[group]), per_leaf[leaf], balance, per_family[group], rank)

    while any(next_by_family.values()) and len(schedule) < limit:
        if controls and n_controls + 1 <= (len(schedule) + 1) * review_fraction:
            schedule.append(controls.popleft())
            n_controls += 1
            continue
        native = bool(next_by_family[True]) and (not next_by_family[False] or
                                                n_native + 1 <= (len(schedule) + 1) * native_fraction)
        pool, leaders = pools[native], next_by_family[native]
        group = min(leaders, key=lambda group: family_priority(group, pool, leaders))
        leaf = leaders[group]
        _, row = pool[group][leaf].popleft()
        schedule.append(row)
        n_native += int(is_native(row))
        roots[group.partition("/")[0]] += 1
        formats[row["format"]] += 1
        languages[row["fixture_language"]] += 1
        per_family[group] += 1
        per_leaf[leaf] += 1
        if not pool[group][leaf]:
            del pool[group][leaf]
        for kind, groups in pools.items():
            if groups.get(group):
                next_by_family[kind][group] = next_leaf(groups, group)
            else:
                next_by_family[kind].pop(group, None)
    return schedule, {
        "pool_rows": pool_rows,
        "pool_families": len(pool_families), "pool_leaves": len(pool_leaves),
        "prior_positive_families": len(prior_families), "prior_positive_leaves": len(prior_leaves),
        "planned_examples": len(schedule), "planned_new_families": len(set(per_family) - prior_families),
        "planned_new_leaves": len(set(per_leaf) - prior_leaves), "planned_review_controls": n_controls,
        "planned_native_examples": n_native,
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
        "native_positive_examples_this_run": sum(is_native(row) for row in current),
    }
