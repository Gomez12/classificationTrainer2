"""Present recorded EZ-base quality and supplier coverage in the offline dashboard."""

from html import escape
from pathlib import Path

from framework.methodology.state import read_json
from framework.reporting.html import STYLE, table


TASK = Path(__file__).resolve().parents[1]
ARMS = ("reference", "challenger")
TITLE = "EZ-base classification"
DASHBOARD_STYLE = """
:root{--ink:#152835;--muted:#4d6272;--line:#d5e1e9;--accent:#04715c;--wash:#eef3f7;--prior:#60778b}
main{max-width:1180px;padding:34px 24px 54px}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:20px}
header h1{font-size:clamp(2.25rem,6vw,3.45rem);margin:0 0 6px}
header p{margin:0;color:var(--muted)}
header nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px 14px}
header .live-link{border:1px solid var(--line);background:var(--surface);padding:8px 13px;border-radius:6px}
section{border-radius:10px;padding:24px;margin:14px 0}
section h2{font-size:1.37rem;line-height:1.2;margin:0 0 12px}
section h3{font-size:1rem;margin:0 0 8px}
.hero{border-top:4px solid var(--accent)}
.release-chart{margin:16px 0 20px}
.milestone-grid{display:grid;gap:20px}
.milestone-grid.with-targeted{grid-template-columns:minmax(0,1fr) minmax(13rem,25%)}
.milestone-axis,.milestone-label{display:flex;align-items:baseline;justify-content:space-between;gap:4px 12px}
.milestone-axis{color:var(--muted);font-size:.82rem}
.milestone-row{margin-top:10px}
.milestone-label>div{overflow-wrap:anywhere}
.milestone-label .run-meta{display:block}
.milestone-rate{font-size:clamp(1.5rem,3.4vw,2.45rem);line-height:1;letter-spacing:-.04em;color:var(--prior)}
.milestone-row.candidate .milestone-rate{color:var(--accent)}
.milestone-track{height:13px;margin-top:5px;border-inline-end:2px dashed var(--muted);background:#e8eff4}
.milestone-track span{display:block;height:100%;background:var(--prior);border-radius:0 3px 3px 0}
.milestone-row.candidate .milestone-track span{background:var(--accent)}
.milestone-targeted{align-content:center;padding:14px;border:1px dashed var(--prior);border-radius:6px;background:#f4f8fa;overflow-wrap:anywhere}
.milestone-targeted p:last-child,.key-metrics dl{margin:0}
.milestone-targeted strong{display:block;margin-bottom:6px}
.milestone-change{font-size:1rem;font-weight:680;color:var(--accent)}
.chart-legend{display:flex;flex-wrap:wrap;gap:6px 19px;margin:0 0 12px;color:var(--muted);font-size:.86rem}
.chart-legend span::before{content:"";display:inline-block;width:18px;margin-right:6px;vertical-align:middle;border-top:2px solid var(--prior)}
.chart-legend .candidate::before{border-color:var(--accent);border-width:3px}
.chart-legend .golden::before{border-color:var(--muted);border-top-style:dashed}
.quality-chart{margin:0 0 18px}
.plot-shell{display:grid;grid-template-columns:3.1rem minmax(0,1fr);padding:7px 16px 0 0}
.plot-y,.plot{height:clamp(165px,23vw,245px);position:relative}
.plot-y span,.gridline,.plot-point{position:absolute;top:var(--y)}
.plot-y span{transform:translateY(-50%);right:8px;color:var(--muted);font-size:.77rem}
.plot{background:linear-gradient(180deg,#f0f8f6,#fff);border-left:1px solid var(--line)}
.gridline{border-top:1px solid var(--line);width:100%}
.gridline.golden{border-top:1px dashed var(--muted)}
.plot svg{width:100%;height:100%;display:block}
.plot polyline{fill:none;stroke:var(--prior);stroke-width:2.5;vector-effect:non-scaling-stroke}
.plot polyline.candidate{stroke:var(--accent);stroke-width:3}
.plot-point{left:var(--x);width:9px;height:9px;border:2px solid var(--surface);background:var(--prior);border-radius:50%;transform:translate(-50%,-50%)}
.plot-point.candidate{background:var(--accent)}
.plot-x{grid-column:2;display:flex;justify-content:space-between;font-size:.79rem;color:var(--muted);margin:7px 0 2px;gap:6px}
figcaption,.scope{font-size:.87rem;color:var(--muted);margin:8px 0 0}
.key-metrics,.supplier-evidence{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,14rem),1fr));gap:12px;margin:14px 0}
.key-metrics dl,.supplier-evidence article{padding:12px 14px;background:#f4f8fa;border:1px solid var(--line);border-radius:6px}
.key-metrics dt{font-size:.84rem;color:var(--muted)}
.key-metrics dd{margin:0}
.key-metrics strong,.supplier-evidence strong{font-size:1.32rem}
.evidence-limit{margin:12px 0;color:var(--muted)}
details{margin-top:13px}
details summary{cursor:pointer;color:var(--accent);font-weight:630}
details[open] summary{margin-bottom:8px}
summary:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.table-scroll{overflow-x:auto;margin:10px 0}
.table-scroll table{min-width:27rem}
.supplier .table-scroll table{min-width:0}
.run-meta{font-size:.85rem;color:var(--muted)}
@media(max-width:540px){
main{padding:20px 13px 42px}section{padding:15px}.plot-shell{grid-template-columns:2.5rem minmax(0,1fr);padding-right:10px}
.milestone-grid.with-targeted{grid-template-columns:1fr;gap:12px}.milestone-axis{align-items:flex-start}
.plot-x{font-size:.7rem}header nav{font-size:.88rem}.key-metrics{grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.key-metrics dl{padding:8px}.key-metrics dt,.key-metrics .run-meta{font-size:.73rem}.key-metrics strong{font-size:1.1rem}
.supplier table{table-layout:fixed;font-size:.84rem}.supplier th:first-child{width:31%}.supplier th:nth-child(2){width:25%}
}
"""


def ratio(values, numerator, denominator):
    count, total = values.get(numerator, 0), values.get(denominator, 0)
    return f"{count:,} / {total:,} · {count / total:.1%}" if total else "—"


def scroll_table(columns, rows):
    return "<div class='table-scroll' tabindex='0'>" + table(columns, rows) + "</div>"


def paired_checkpoints(archive):
    """Accumulate disjoint, paired panels from the recorded confirmation only."""
    summary = archive["confirmation_summary"]
    rounds = {run["round"]: run for run in archive.get("rounds", [])}
    cases, eligible = 0, 0
    totals = dict.fromkeys(ARMS, 0)
    points = []
    for panel in summary.get("panels", []):
        count = panel["paired"]
        if not count:
            continue
        run = rounds.get(panel["round"], {})
        metrics = [run.get("metrics", {}).get(arm, {}).get("synthetic", {}) for arm in ARMS]
        if (not run.get("teacher_review") or panel["offset"] != cases
                or any(values.get("cases") != count for values in metrics)
                or metrics[0].get("eligible", 0) != metrics[1].get("eligible", 0)):
            return []
        cases += count
        eligible += metrics[0].get("eligible", 0)
        for arm, values in zip(ARMS, metrics):
            totals[arm] += values.get("correct", 0)
        if eligible:
            time = run.get("updated_at", "").partition("T")[2][:5]
            points.append({"round": panel["round"], "time": time, "cases": cases, "eligible": eligible, **totals})
    result = summary["metrics"]
    if (cases != summary["records"] or any(
        totals[arm] != result[arm].get("correct", 0) or eligible != result[arm].get("eligible", 0) for arm in ARMS
    )):
        return []
    return points


def quality_chart(points, labels):
    if not points:
        return ""
    ticks = (100, 75, 50, 25, 0)
    axis = "".join(f"<span style='--y:{100-p}%'>{p}%</span>" for p in ticks)
    grid = "".join(
        f"<div class='gridline{' golden' if p == 100 else ''}' style='--y:{100-p}%'></div>" for p in ticks
    )
    lines, markers = [], []
    positions = [50] if len(points) == 1 else [i * 100 / (len(points) - 1) for i in range(len(points))]
    for arm, css in zip(ARMS, ("reference", "candidate")):
        ordinates = [100 * (1 - point[arm] / point["eligible"]) for point in points]
        coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in zip(positions, ordinates))
        lines.append(f"<polyline class='{css}' points='{coords}'/>")
        markers.extend(f"<span class='plot-point {css}' style='--x:{x:.3f}%;--y:{y:.3f}%'></span>"
                       for x, y in zip(positions, ordinates))
    horizontal = "".join(f"<span>{point['eligible']:,}</span>" for point in points)
    return (
        "<figure class='quality-chart'><div class='chart-legend'>"
        + "".join(f"<span class='{css}'>{escape(label)}</span>" for css, label in zip(
            ("golden", "reference", "candidate"), ("Teacher / Golden reference", *labels)
        ))
        + "</div><div class='plot-shell' aria-hidden='true'>"
        + f"<div class='plot-y'>{axis}</div><div class='plot'>{grid}"
        + "<svg viewBox='0 0 100 100' preserveAspectRatio='none'>"
        + "".join(lines) + "</svg>" + "".join(markers)
        + f"</div><div class='plot-x'>{horizontal}</div></div>"
        + "<figcaption>Exact level-4 matches as the number of labeled articles grows. Each checkpoint adds a "
          "new part of the same frozen set for both versions.</figcaption></figure>"
    )


def release_milestones(reference, candidate, labels, targeted_release):
    total = candidate["eligible"]
    if reference.get("eligible") != total:
        return ""
    rows, rates = [], []
    for label, values, css in zip(labels, (reference, candidate), ("reference", "candidate")):
        exact = values.get("correct", 0)
        rate = exact / total
        rates.append(rate)
        rows.append(
            f"<div class='milestone-row {css}'><div class='milestone-label'>"
            f"<div><strong>{escape(label)}</strong><span class='run-meta'>{exact:,} / {total:,} exact</span></div>"
            f"<strong class='milestone-rate'>{rate:.1%}</strong></div>"
            f"<div class='milestone-track' aria-hidden='true'><span style='width:{rate:.3%}'></span></div></div>"
        )
    targeted = ""
    if targeted_release:
        targeted = (
            f"<aside class='milestone-targeted'><strong>{escape(targeted_release)}</strong>"
            "<p>Targeted checks only</p><p class='run-meta'>Comparable full-cohort score pending.</p></aside>"
        )
    change = (rates[1] - rates[0]) * 100
    grid_class = "milestone-grid with-targeted" if targeted else "milestone-grid"
    return (
        f"<figure class='release-chart'><div class='{grid_class}'><div class='milestone-measured'>"
        f"<div class='milestone-axis'><span>Same {total:,} Teacher-labeled articles</span>"
        "<span>100% Golden reference</span></div>"
        + "".join(rows) + "</div>" + targeted + "</div>"
        f"<figcaption class='milestone-change'>{change:+.1f} percentage points in exact level-4 match"
        " across the two releases.</figcaption></figure>"
    )


def metric_cards(rows):
    return "<div class='key-metrics'>" + "".join(
        f"<dl><dt>{escape(label)}</dt><dd><strong>{escape(value)}</strong></dd>"
        f"<dd class='run-meta'>{escape(detail)}</dd></dl>" for label, value, detail in rows
    ) + "</div>"


def benchmark(state, session, archive):
    summary = archive["confirmation_summary"]
    reference, candidate = (summary["metrics"][arm] for arm in ARMS)
    latest_eligible = candidate.get("eligible", 0)
    if not latest_eligible:
        return "<p>The frozen cohort is awaiting scored articles.</p>"
    labels = ("Reference runtime", "Experimental candidate")
    unresolved = None
    pending = state.get("pending_confirmation", {})
    if pending.get("confirmation_session") == session["id"]:
        labels = (pending.get("reference_bundle") or labels[0], pending.get("bundle") or labels[1])
        if pending.get("dataset"):
            manifest = (TASK / pending["dataset"]).with_suffix(".manifest.json")
            if manifest.is_file():
                unresolved = read_json(manifest).get("unresolved")
    recommended = state.get("recommended_experimental_candidate")
    milestones = release_milestones(reference, candidate, labels, recommended if recommended not in labels else None)
    points = paired_checkpoints(archive)
    cards = []
    for label, numerator, denominator in (
        ("Coverage of labeled cases", "eligible_classified", "eligible"),
        ("Exact match on classified, labeled cases", "correct", "eligible_classified"),
        ("Appropriate abstention", "appropriate_abstentions", "ambiguous"),
    ):
        count, total = candidate.get(numerator, 0), candidate.get(denominator, 0)
        cards.append((label, f"{count / total:.1%}" if total else "—", f"{count:,} / {total:,}"))
    caveat = (f"{summary['records']:,} / {summary['target']:,} scorable cases evaluated. "
              f"The Teacher supplied {latest_eligible:,} level-4 references. "
              f"{candidate.get('ambiguous', 0):,} cases were designed to warrant abstention.")
    if unresolved is not None:
        caveat += f" {unresolved:,} unresolved labels were excluded."
    groups, group_rate = candidate.get("eligible_groups"), candidate.get("equal_group_weight_exact")
    if groups and group_rate is not None:
        caveat += f" Equal weighting across {groups:,} product groups gives {group_rate:.1%} exact."
    workwear = summary.get("breakdowns", {}).get("challenger", {}).get("segment/Werkkleding", {})
    if workwear.get("cases"):
        caveat += f" {workwear['cases']:,} of the scored cases are workwear."
    details = "<details><summary>View cumulative trace and exact counts</summary>"
    details += quality_chart(points, labels)
    details += scroll_table(("Measure", *labels), [
        (label, ratio(reference, numerator, denominator), ratio(candidate, numerator, denominator))
        for label, numerator, denominator in (
            ("Exact / Teacher-labeled", "correct", "eligible"),
            ("Classified / Teacher-labeled", "eligible_classified", "eligible"),
            ("Exact / classified on labeled cases", "correct", "eligible_classified"),
            ("Appropriate abstentions", "appropriate_abstentions", "ambiguous"),
            ("All classifications / scored", "classified", "cases"),
        )
    ])
    if points:
        details += scroll_table(("Run", "Measured at (UTC)", "Scored", "Golden level-4 labels", *labels), [
            (point["round"], point["time"] or "—", f"{point['cases']:,}", f"{point['eligible']:,}",
             *(f"{point[arm]:,} / {point['eligible']:,}" for arm in ARMS)) for point in points
        ])
    return milestones + metric_cards(cards) + f"<p class='scope'>{caveat}</p>" + details + "</details>"


def reviewed_runs(archives):
    return [run for _, archive in archives for run in reversed(archive.get("rounds", []))
            if run.get("teacher_review")]


def supplier_evidence(trial, archives, recommended):
    runs = reviewed_runs(archives)
    files = trial.get("files", {})
    identified = sum(item["identified"] for item in files.values())
    ingested = sum(item["articles"] for item in files.values())
    headline = (f"<p><strong>{identified:,} / {ingested:,} actual articles ingested with an identifier.</strong> "
                f"{len(files)} DirtyInput exports.</p>" if files else "<p>Supplier ingestion has yet to be recorded.</p>")
    native = {}
    for run in runs:
        review = run.get("native_review")
        if review and all(run.get("metrics", {}).get(arm, {}).get("native_teacher", {}).get("cases") for arm in ARMS):
            native.setdefault((review["source"], review["id"]), []).append(run)
    cards, coverage = [], {}
    for (source, _), results in native.items():
        first = next((r for r in reversed(results)
                      if r["native_review"].get("purpose", "predeclared_provisional_review") != "development_replay"), None)
        replay = next((r for r in results if r["native_review"].get("purpose") == "development_replay"), None)
        if first:
            review = first["native_review"]
            before, after = (first["metrics"][arm]["native_teacher"] for arm in ARMS)
            release = review.get("candidate_label") or first.get("standalone_bundle", {}).get("release_id")
            eligible = review["eligible"]
            labeled = after["labeled"]
            if after["cases"] > coverage.get(source, (0,))[0]:
                coverage[source] = after["cases"], eligible, labeled
            source_records = review.get("source_records") or files.get(source, {}).get("articles")
            source_scope = f" from a {source_records:,}-article export" if source_records else ""
            cards.append(
                f"<article><h3>{escape(source)} · provisional level-4 review</h3>"
                f"<p><strong>{labeled.get('correct', 0):,} / {labeled.get('eligible', 0):,} exact</strong>"
                + (f" · {escape(release)}" if release else "") + "</p>"
                f"<p class='run-meta'>{after['cases']:,} / {review['records']:,} review records processed{source_scope} · "
                f"{after.get('classified', 0):,} / {after['cases']:,} issued · "
                f"{review['records'] - eligible:,} unresolved references.</p>"
                f"<p>{escape(review.get('reference_label') or 'Earlier policy')} "
                f"{ratio(before['labeled'], 'correct', 'eligible')}. "
                f"The Teacher fixed the provisional labels before evaluation (run {first['round']}).</p></article>"
            )
        if replay:
            before, after = (replay["metrics"][arm]["native_teacher"] for arm in ARMS)
            cases = after["cases"]
            policy = replay["native_review"].get("candidate_label") or "Experimental policy"
            cards.append(
                f"<article><h3>{escape(source)} · development replay</h3>"
                f"<p><strong>{ratio(after['labeled'], 'correct', 'eligible')} exact</strong></p>"
                f"<p>{escape(policy)} · {cases:,} records replayed · {after.get('classified', 0):,} labels issued.</p>"
                f"<p class='run-meta'>Reference policy {ratio(before['labeled'], 'correct', 'eligible')}. "
                f"Previously reviewed cases reused for tuning (run {replay['round']}).</p></article>"
            )
    audits = [run for run in runs if run.get("audit") == "holdout"
              and run.get("metrics", {}).get("challenger", {}).get("audit", {}).get("cases")]
    audit_run = next((run for run in audits if recommended and
                      run.get("standalone_bundle", {}).get("release_id") == recommended), None)
    audit_run = audit_run or (audits[0] if audits else None)
    if audit_run:
        audit = audit_run["metrics"]["challenger"]["audit"]
        cases = audit["cases"]
        cards.append(
            "<article><h3>Supplier audit · broad product type</h3>"
            f"<p><strong>{audit.get('compatible', 0):,} / {cases:,} matched</strong></p>"
            f"<p>{audit.get('classified', 0):,} / {cases:,} classified · "
            f"{audit.get('needs_review', 0):,} sent for review.</p>"
            f"<p class='run-meta'>Teacher-reviewed product types (run {audit_run['round']}).</p></article>"
        )
    rows = []
    for source, item in files.items():
        if source in coverage:
            measured, labeled, outcomes = coverage[source]
            review = f"{measured:,} / {item['articles']:,} evaluated · {labeled:,} provisional labels"
            if outcomes.get("eligible"):
                review += f" · {outcomes.get('correct', 0):,} / {outcomes['eligible']:,} exact"
        else:
            review = "Level-4 evaluation pending"
        rows.append((source, f"{item['identified']:,} / {item['articles']:,}", review))
    return (
        headline + ("<div class='supplier-evidence'>" + "".join(cards) + "</div>" if cards else "")
        + (scroll_table(("DirtyInput export", "Ingested", "Native level-4 evidence"), rows) if rows else "")
        + "<p class='evidence-limit'><strong>Independent real level-4 accuracy remains unverified.</strong> "
          "The provisional and broad-type reviews cover a small share of the exports. "
          "Representative coverage across suppliers and product categories remains open.</p>"
    )


def render_index(path, overview, background, recommended, live):
    status = f"Experimental package · {recommended}" if recommended else "Experimental package evaluation"
    live_link = ""
    if live:
        href, label = live
        live_link = f"<a class='live-link' href='{escape(href, quote=True)}'>{escape(label)}</a>"
    sections = "".join(f"<section id='{css}' class='{css}'><h2>{escape(title)}</h2>{body}</section>"
                       for css, title, body in overview)
    history = "".join(f"<details><summary>{escape(title)}</summary>{body}</details>"
                      for title, body in background)
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{TITLE}</title><style>{STYLE}{DASHBOARD_STYLE}</style></head>"
        f"<body><main><header><div><h1>{TITLE}</h1><p>{escape(status)}</p></div>"
        f"<nav aria-label='Evaluation links'>{live_link}<a href='#supplier'>DirtyInput evidence</a></nav></header>"
        + sections + "<section><h2>Supporting data and history</h2>" + history + "</section></main></body></html>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
