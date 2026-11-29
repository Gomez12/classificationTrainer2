"""Render comparable model outcomes from the task's archived Teacher measurements."""

from collections import defaultdict
from html import escape

from framework.methodology.state import read_json


STYLE = """
<style>
.quality-prepared{background:var(--wash);border:1px solid var(--line);border-radius:8px;
padding:14px 16px;margin:0 0 18px}
.quality-prepared p{margin:0 0 4px}
.quality-prepared p:last-child{margin:0;font-size:.88rem}
.quality-history h3{margin:24px 0 8px;font-size:1.05rem}
.quality-history p{font-size:.9rem}
.quality-selected{margin-bottom:18px;padding:12px 16px;background:#eef7f5;border-radius:8px}
.quality-selected p{margin:0}
.quality-selected small{display:block}
.quality-highlights{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:12px}
.quality-highlight{min-width:0;padding:14px;border:1px solid var(--line);border-radius:8px}
.quality-highlight h4{margin:0 0 4px;font-size:.96rem}
.quality-highlight p{margin:8px 0}
.quality-highlight small{display:block;overflow-wrap:anywhere}
.quality-highlight a{font-size:.84rem}
.quality-result,.quality-highlight,.quality-table{font-variant-numeric:tabular-nums}
.quality-change{font-weight:650}
.quality-up{color:#06685e}.quality-down{color:#9b3227}.quality-mixed{color:#785517}
.quality-muted{color:var(--muted)}
.quality-track{position:relative;margin:12px 4px;height:6px;border-radius:6px;background:#dce6eb}
.quality-track span{position:absolute;top:50%;width:12px;height:12px;border-radius:50%;
transform:translate(-50%,-50%);border:2px solid currentColor;background:#fff}
.quality-track span:last-child{background:currentColor}
.quality-history details,.dashboard-details details{border-top:1px solid var(--line);padding:9px 0}
.quality-history summary,.dashboard-details summary{cursor:pointer;color:var(--accent);overflow-wrap:anywhere}
.quality-history details[open]>summary,.dashboard-details details[open]>summary{margin-bottom:8px}
.quality-history details details{margin-left:14px}
.quality-table{overflow:auto}
.quality-table th{min-width:5.5rem;font-size:.84rem}
.quality-table th:first-child{min-width:12rem}
.quality-table tbody th{color:var(--ink)}
.quality-table small{display:block}
.dashboard-details .dashboard-section{overflow:auto;margin-top:14px}
.dashboard-section h3{margin:0 0 8px;font-size:1rem}
.quality-history [id]{scroll-margin-top:16px}
</style>
"""


def panel_measurements(panel, runs):
    measurements = {}
    cohort = None
    for comparison in panel["runs"]:
        run = runs.get(comparison["id"])
        if not run or not run.get("review"):
            continue
        scores = run["scores"][comparison["panel"]]
        for arm, version in comparison["versions"].items():
            metric = scores[arm]
            if not metric["eligible"]:
                continue
            sample = (metric["records"], metric["eligible"], metric["controls"])
            if cohort is not None and sample != cohort:
                raise ValueError(f"Quality history combines different evaluation samples in {panel['title']}")
            if version in measurements and measurements[version] != metric:
                raise ValueError(f"Quality history has conflicting measurements for {version}")
            cohort = sample
            measurements[version] = metric
    return measurements


def outcomes(metric):
    exact, wrong = metric["correct"], metric["wrong"]
    abstained = metric["eligible"] - exact - wrong
    return exact, wrong, abstained, metric["reviewed"]


def assessment(exact, wrong, reviewed):
    changes = (exact, -wrong, reviewed)
    if max(changes) > 0 and min(changes) < 0:
        return "Trade-off", "mixed"
    if max(changes) > 0:
        return "Improved", "up"
    if min(changes) < 0:
        return "Regressed", "down"
    return "Same totals", "muted"


def change_text(change, units="", *, decimals=0):
    if change == 0:
        return f"0{units}"
    return f"{'+' if change > 0 else '−'}{abs(change):,.{decimals}f}{units}"


def comparison_delta(metric, reference):
    return tuple(after - before for after, before in zip(outcomes(metric), outcomes(reference)))


def describe_count(change, label):
    if change == 0:
        return f"Same number of {label}"
    return f"{abs(change):,} {'more' if change > 0 else 'fewer'} {label}"


def result_cell(value, change=None, direction=0):
    detail = ""
    if change is not None:
        color = "up" if direction > 0 else "down" if direction < 0 else "muted"
        detail = f"<small class='quality-change quality-{color}'>{change}</small>"
    return f"<td>{value}{detail}</td>"


def outcome_row(version, metric, reference_name, reference):
    values = outcomes(metric)
    sample = metric["eligible"]
    label = "<small>Reference for this set</small>"
    if reference_name and reference is None:
        label = f"<small>Awaiting reference · {escape(reference_name)}</small>"
    if reference is None:
        cells = [result_cell(f"{values[0]:,}/{sample:,} · {values[0] / sample:.1%}"),
                 result_cell(f"{values[1]:,}"), result_cell(f"{values[2]:,}")]
        if metric["controls"]:
            cells.append(result_cell(f"{values[3]:,}/{metric['controls']:,}"))
    else:
        exact, wrong, abstained, reviewed = comparison_delta(metric, reference)
        verdict, color = assessment(exact, wrong, reviewed)
        label = f"<small class='quality-{color}'>{verdict} · vs {escape(reference_name)}</small>"
        cells = [
            result_cell(f"{values[0]:,}/{sample:,} · {values[0] / sample:.1%}",
                        f"{change_text(exact / sample * 100, ' pp', decimals=1)} ({change_text(exact)})", exact),
            result_cell(f"{values[1]:,}", change_text(wrong), -wrong),
            result_cell(f"{values[2]:,}", change_text(abstained)),
        ]
        if metric["controls"]:
            cells.append(result_cell(f"{values[3]:,}/{metric['controls']:,}", change_text(reviewed), reviewed))
    return f"<tr><th scope='row'>{escape(version)}{label}</th>{''.join(cells)}</tr>"


def reference_for(panel, version, default):
    if version == default:
        return None
    return panel.get("compare_to", {}).get(version, default)


def comparison_table(panel, measurements, default):
    headings = ["Version and reference", "Exact L4", "Wrong", "Abstained"]
    if next(iter(measurements.values()))["controls"]:
        headings.append("Correct reviews")
    labels = "".join(f"<th scope='col'>{label}</th>" for label in headings)
    rows = []
    versions = sorted(measurements, key=lambda name: name != default)
    for version in versions:
        reference = reference_for(panel, version, default)
        rows.append(outcome_row(version, measurements[version], reference, measurements.get(reference)))
    return (
        "<div class='quality-table' tabindex='0' role='region' aria-label='Version results'>"
        f"<table><thead><tr>{labels}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def highlight_card(title, version, reference_name, metric, reference, sample_title, target):
    eligible = metric["eligible"]
    exact, wrong, abstained, reviewed = comparison_delta(metric, reference)
    verdict, color = assessment(exact, wrong, reviewed)
    before = reference["correct"] / eligible
    after = metric["correct"] / eligible
    return (
        f"<article class='quality-highlight'><h4>{escape(title)}</h4>"
        f"<small>{escape(version)}<br>vs {escape(reference_name)}</small>"
        f"<p class='quality-change quality-{color}'>{verdict} · "
        f"{change_text(exact / eligible * 100, ' pp', decimals=1)} exact</p>"
        f"<div class='quality-track quality-{color}' aria-hidden='true'>"
        f"<span style='left:{before:.4%}'></span><span style='left:{after:.4%}'></span></div>"
        f"<p class='quality-result'>{before:.1%} → {after:.1%} exact"
        f"<small>{reference['correct']:,} → {metric['correct']:,} of {eligible:,} labels matched</small></p>"
        f"<small>{describe_count(wrong, 'wrong labels')} · {describe_count(abstained, 'abstentions')}</small>"
        f"<a href='#{target}'>{escape(sample_title)} · {metric['records']:,} products</a></article>"
    )


def prepared_panel(task, state):
    path = state["datasets"].get("golden_scale_ready")
    if not path:
        return ""
    data = read_json(task / path)
    return (
        "<aside class='quality-prepared'>"
        f"<p><strong>{data['records']:,} input-grounded Golden Synthetic products ready for evaluation</strong></p>"
        f"<p>{data['exact']:,} exact references · {data['review_controls']:,} review controls · "
        f"{data['independent_families']:,} catalog families · {len(data['sources'])} supplier profiles</p>"
        f"<p>{len(data['batches']):,} batches with frozen shortlists · "
        f"<a href='../../{escape(path, quote=True)}'>Dataset manifest</a></p></aside>"
    )


def prepared_training_panel(task, state):
    path = state["datasets"].get("catalog_expanded_training") or state["datasets"].get("million_training_ready")
    if not path:
        return ""
    data = read_json(task / path)
    return (
        "<aside class='quality-prepared'>"
        f"<p><strong>{data['records']:,} synthetic training examples ready</strong></p>"
        f"<p>{data['exact']:,} exact labels · {data['review_controls']:,} review controls · "
        f"{data['families']:,} catalog families · {data['leaves']:,} level-4 categories</p>"
        f"<p>{len(data['shards']):,} training shards · "
        f"<a href='../../{escape(path, quote=True)}'>Training dataset manifest</a></p></aside>"
    )


def catalog_coverage_panel(task, state):
    path = state["datasets"].get("all_catalog_golden_coverage")
    if not path:
        return ""
    data = read_json(task / path)
    origins = data["origin_counts"]
    return (
        "<aside class='quality-prepared'>"
        f"<p><strong>{data['records']:,} Golden Synthetic references across all {data['leaves']:,} level-4 categories</strong></p>"
        f"<p>{origins['direct_category']:,} direct category examples · "
        f"{origins['observed_family']:,} observed family examples · "
        f"{origins['observed_format_only']:,} catalog examples in observed formats</p>"
        "<p>Catalog coverage verified for the full set. "
        f"<a href='../../{escape(path, quote=True)}'>Coverage manifest</a></p></aside>"
    )


def selected_version(state):
    selection = state.get("model_selection", {})
    recipe = selection.get("experimental_recipe") or {}
    steps = recipe.get("checkpoint", {}).get("steps")
    if steps is None:
        return ""
    components = [recipe.get("label") or f"LoRA {steps}"]
    if retrieval := recipe.get("retrieval"):
        components.append(retrieval.replace("_", " "))
    if recipe.get("rank_margins"):
        components.append("rank-aware decision rule")
    evidence = ""
    if basis := selection.get("selection_basis"):
        metric = basis["metrics"]
        evidence = (
            f"<small>{escape(basis['benchmark'])} · "
            f"{metric['correct']:,}/{metric['eligible']:,} exact level-4 matches</small>"
        )
    return (
        "<aside class='quality-selected'><p><strong>Current Teacher reference</strong></p>"
        f"<small>{escape(' · '.join(components))}</small>{evidence}</aside>"
    )


def render_quality_history(task, state, progress):
    registry = task / "experiments/quality-history.json"
    archives = [read_json(task / session["evaluation"]) for session in state["sessions"]
                if session["id"] != progress["session"]] + [progress]
    runs = {entry["id"]: entry for archive in archives for entry in archive["runs"]}
    panels = defaultdict(list)
    highlights = []
    for index, panel in enumerate(read_json(registry)):
        measurements = panel_measurements(panel, runs)
        if not measurements:
            continue
        for version, metric in measurements.items():
            if min(outcomes(metric)) < 0 or metric["reviewed"] > metric["controls"]:
                raise ValueError(f"Quality history has invalid outcome counts for {version}")
        default = panel.get("reference") or next(iter(measurements))
        target = f"evaluation-{index}"
        title = panel["title"]
        sample = next(iter(measurements.values()))
        scope = f"{sample['records']:,} products · {sample['eligible']:,} exact references"
        if sample["controls"]:
            scope += f" · {sample['controls']:,} review controls"
        qualifier = " · Pilot" if panel.get("pilot") else " · Diagnostic" if panel.get("diagnostic") else ""
        content = (
            f"<details><summary>{escape(title)} <small>· {scope}{qualifier}</small></summary>"
            f"<p id='{target}'>{escape(panel['note'])}</p>"
            f"{comparison_table(panel, measurements, default)}</details>"
        )
        panels[panel.get("input")].append(content)
        for highlight in panel.get("highlights", ()):
            version = highlight["version"]
            reference = reference_for(panel, version, default)
            if version in measurements and reference in measurements:
                highlights.append(highlight_card(
                    highlight["title"], version, reference, measurements[version], measurements[reference],
                    title, target,
                ))
    prepared = prepared_training_panel(task, state) + catalog_coverage_panel(task, state) + prepared_panel(task, state)
    overview = selected_version(state)
    try:
        from dashboard_coverage import render_coverage

        coverage = render_coverage(task, state, progress, archives)
    except ModuleNotFoundError as error:
        if error.name != "dashboard_coverage":
            raise
        coverage = ""
    except (KeyError, OSError, ValueError):
        coverage = "<p>Coverage counts are unavailable for this snapshot.</p>"
    if coverage:
        overview += f"<div class='quality-table'>{coverage}</div>"
    if highlights:
        overview += (
            "<p>Each comparison uses the same products and reference labels for both versions. "
            "Exact level-4 match rates include abstentions in the denominator. "
            "Changes in exact rate are shown in percentage points (pp).</p>"
            f"<div class='quality-highlights'>{''.join(highlights)}</div>"
        )
    groups = (
        ("dirty", "DirtyInput version comparisons"),
        ("synthetic", "Golden Synthetic version comparisons"),
    )
    if panels:
        overview += (
            "<h3>All version comparisons</h3><p>Each change uses the named reference version on that test set. "
            "Correct reviews are counted among cases where review was expected.</p>"
        )
        for kind, label in groups:
            if panels.get(kind):
                block = "".join(panels.pop(kind))
                overview += f"<details><summary>{label}</summary>{block}</details>"
        for group in panels.values():
            overview += "".join(group)
    if prepared:
        overview += f"<details><summary>Dataset inventory</summary>{prepared}</details>"
    return f"{STYLE}<div class='quality-history'>{overview}</div>" if overview else ""
