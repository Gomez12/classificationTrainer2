"""Render comparable model outcomes from the task's archived Teacher measurements."""

from html import escape

from framework.methodology.state import read_json


STYLE = """
<style>
.quality-prepared{background:var(--wash);border:1px solid var(--line);border-radius:8px;
padding:14px 16px;margin:0 0 18px}
.quality-prepared p{margin:0 0 4px}
.quality-prepared p:last-child{margin:0;font-size:.88rem}
.quality-history{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
.quality-history>:first-child,.quality-history details{grid-column:1/-1}
.quality-panel+.quality-panel{padding-top:20px;border-top:1px solid var(--line)}
.quality-panel h3{margin:0 0 3px;font-size:1.05rem}
.quality-panel p,.quality-legend{color:var(--muted);font-size:.88rem}
.quality-outcomes{display:grid;gap:14px;padding:0;list-style:none}
.quality-outcomes li{margin:0}
.quality-row{display:flex;align-items:baseline;justify-content:space-between;gap:4px 14px;flex-wrap:wrap}
.quality-row strong,.quality-counts{font-variant-numeric:tabular-nums}
.quality-counts{display:block;margin-top:4px;font-size:.84rem}
.quality-bar{height:12px;display:flex;overflow:hidden;border-radius:4px;margin-top:4px}
.quality-exact{background:#08766c}.quality-wrong{background:#b64432}.quality-review{background:#dce6eb}
.quality-legend{display:flex;gap:6px 18px;flex-wrap:wrap;margin-bottom:18px}
.quality-key{display:inline-block;width:.7em;height:.7em;border-radius:2px;margin-right:6px}
.quality-history details{border-top:1px solid var(--line);padding-top:14px}
.quality-history summary{cursor:pointer;color:var(--accent)}
.quality-history details .quality-panel{padding-top:10px}
@media(max-width:680px){.quality-history{grid-template-columns:minmax(0,1fr)}}
</style>
"""


def archived_runs(task, state, progress):
    runs = {}
    for session in state["sessions"]:
        if session["id"] != progress["session"]:
            archive = read_json(task / session["evaluation"])
            runs.update((entry["id"], entry) for entry in archive["runs"])
    runs.update((entry["id"], entry) for entry in progress["runs"])
    return runs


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


def outcome_row(version, metric):
    eligible, correct, wrong = (metric[key] for key in ("eligible", "correct", "wrong"))
    abstained = eligible - correct - wrong
    if min(correct, wrong, abstained) < 0:
        raise ValueError(f"Quality history has invalid outcome counts for {version}")
    bar = "".join(
        f"<span class='quality-{kind}' style='flex-basis:{count / eligible:.6%}'></span>"
        for kind, count in (("exact", correct), ("wrong", wrong), ("review", abstained))
    )
    controls = ""
    if metric["controls"]:
        controls = f" · Review controls {metric['reviewed']:,}/{metric['controls']:,}"
    return (
        f"<li><div class='quality-row'><strong>{escape(version)}</strong>"
        f"<strong>{correct / eligible:.1%} exact</strong></div>"
        f"<div class='quality-bar' aria-hidden='true'>{bar}</div>"
        f"<small class='quality-counts'>{correct:,}/{eligible:,} exact · {wrong:,} wrong · "
        f"{abstained:,} abstained{controls}</small></li>"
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
        "<p>Catalog coverage verified. Model scoring is pending. "
        f"<a href='../../{escape(path, quote=True)}'>Coverage manifest</a></p></aside>"
    )


def render_quality_history(task, state, progress):
    registry = task / "experiments/quality-history.json"
    runs = archived_runs(task, state, progress)
    chronology = {run_id: index for index, run_id in enumerate(runs)}
    panels = []
    latest = (-1, "")
    for panel in read_json(registry):
        measurements = panel_measurements(panel, runs)
        if not measurements:
            continue
        rows = "".join(outcome_row(version, metric) for version, metric in measurements.items())
        content = (
            f"<div class='quality-panel'><h3>{escape(panel['title'])}</h3>"
            f"<p>{escape(panel['note'])}</p><ul class='quality-outcomes'>{rows}</ul></div>"
        )
        if panel.get("pilot"):
            total = next(iter(measurements.values()))["records"]
            content = f"<details><summary>Earlier pilot · {total:,} products</summary>{content}</details>"
        elif panel.get("diagnostic"):
            total = next(iter(measurements.values()))["records"]
            title = escape(panel["title"])
            content = f"<details><summary>{title} · {total:,} products</summary>{content}</details>"
        else:
            last = max((entry for entry in panel["runs"] if runs.get(entry["id"], {}).get("review")),
                       key=lambda entry: chronology[entry["id"]])
            latest = max(latest, (chronology[last["id"]], next(reversed(measurements))))
        panels.append(content)
    prepared = prepared_training_panel(task, state) + catalog_coverage_panel(task, state) + prepared_panel(task, state)
    if not panels:
        return STYLE + prepared if prepared else ""
    status = f"<p><strong>Latest measured model · {escape(latest[1])}</strong></p>" if latest[1] else ""
    legend = "".join(
        f"<span><span class='quality-key quality-{kind}' aria-hidden='true'></span>{label}</span>"
        for kind, label in (("exact", "Exact level 4"), ("wrong", "Wrong"), ("review", "Abstained"))
    )
    return (
        STYLE + prepared + status + "<p>Each chart compares models on the same products. Percentages use all products "
        "with an exact reference. Review controls track correct abstentions on separate cases.</p>"
        f"<div class='quality-legend'>{legend}</div><div class='quality-history'>{''.join(panels)}</div>"
    )
