"""Present recorded EZ-base quality and supplier coverage in the offline dashboard."""

from html import escape
from pathlib import Path

from framework.methodology.state import digest, read_json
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
.hero,.matched-native{border-top:4px solid var(--accent)}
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
.native-exact{margin:0 0 12px}
.native-exact figcaption{margin:0 0 5px}
.native-exact dl{margin:0}
.native-exact dl>div{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:3px 8px;margin-top:6px;font-size:.86rem}
.native-exact dt{overflow-wrap:anywhere}
.native-exact dd{margin:0;font-weight:660;white-space:nowrap}
.native-exact .milestone-track{grid-column:1 / -1;height:6px;margin:0}
.native-exact .candidate .milestone-track span{background:var(--accent)}
.evidence-limit{margin:12px 0;color:var(--muted)}
details{margin-top:13px}
details summary{cursor:pointer;color:var(--accent);font-weight:630}
details[open] summary{margin-bottom:8px}
summary:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.table-scroll{overflow-x:auto;margin:10px 0}
.table-scroll table{min-width:27rem}
.supplier .table-scroll table{min-width:0}
.supplier .standalone-coverage table{min-width:36rem;table-layout:auto}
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


def common_cohort_releases(summary, labels, manifest, benchmarks):
    """Connect complete measurements to their matching recorded predecessors."""
    releases = {label: (summary["metrics"][arm], "Frozen Golden Synthetic comparison")
                for arm, label in zip(ARMS, labels)}
    if not manifest:
        return releases
    cases = manifest["records"] - manifest["unresolved"]
    eligible = manifest["eligible"]
    ambiguous = manifest["deliberate_review"]
    population = {"cases": cases, "eligible": eligible, "ambiguous": ambiguous}

    def matches_population(metrics):
        return all(metrics.get(key) == number for key, number in population.items())

    if (summary["records"] != cases or summary["target"] != cases or cases != eligible + ambiguous
            or not all(matches_population(metrics) for metrics, _ in releases.values())):
        return releases
    while True:
        accepted = len(releases)
        for release, entry in benchmarks.items():
            predecessor = entry.get("reference_release_id")
            if (release in releases or entry.get("release_id") != release or predecessor not in releases
                    or entry.get("status") != "complete" or entry.get("dataset_sha256") != manifest["sha256"]):
                continue
            result = entry.get("result", {})
            metrics = result.get("metrics", {})
            challenger = metrics.get("challenger", {})
            if (result.get("records") == cases == result.get("target")
                    and metrics.get("reference") == releases[predecessor][0]
                    and matches_population(challenger)
                    and 0 <= challenger.get("correct", -1) <= challenger.get("eligible_classified", -1) <= eligible
                    and 0 <= challenger.get("appropriate_abstentions", -1) <= ambiguous):
                releases[release] = (challenger, entry.get("basis") or "Same-cohort replay")
        if len(releases) == accepted:
            return releases


def release_milestones(releases, targeted_release, progress, *, reference_caption="100% Golden reference"):
    if len(releases) < 2:
        return ""
    total = next(iter(releases.values()))[0]["eligible"]
    if not total or any(metrics.get("eligible") != total for metrics, _ in releases.values()):
        return ""
    rows, rates = [], []
    latest_release = next(reversed(releases))
    for label, (values, _) in releases.items():
        exact = values.get("correct", 0)
        rate = exact / total
        rates.append(rate)
        css = "candidate" if label == latest_release else "reference"
        rows.append(
            f"<div class='milestone-row {css}'><div class='milestone-label'>"
            f"<div><strong>{escape(label)}</strong><span class='run-meta'>{exact:,} / {total:,} exact</span></div>"
            f"<strong class='milestone-rate'>{rate:.1%}</strong></div>"
            f"<div class='milestone-track' aria-hidden='true'><span style='width:{rate:.3%}'></span></div></div>"
        )
    targeted = ""
    if targeted_release:
        status = "<p>Targeted checks only</p><p class='run-meta'>Comparable full-cohort score pending.</p>"
        if progress:
            measured, planned = progress
            status = (f"<p>Common-cohort replay in progress</p>"
                      f"<p class='run-meta'>{measured:,} / {planned:,} cases measured.</p>")
        targeted = (
            f"<aside class='milestone-targeted'><strong>{escape(targeted_release)}</strong>"
            + status + "</aside>"
        )
    change = (rates[-1] - rates[0]) * 100
    first_release = next(iter(releases))
    grid_class = "milestone-grid with-targeted" if targeted else "milestone-grid"
    return (
        f"<figure class='release-chart'><div class='{grid_class}'><div class='milestone-measured'>"
        f"<div class='milestone-axis'><span>Same {total:,} Teacher-labeled articles</span>"
        f"<span>{escape(reference_caption)}</span></div>"
        + "".join(rows) + "</div>" + targeted + "</div>"
        f"<figcaption class='milestone-change'>{change:+.1f} percentage points in exact level-4 match"
        f" from {escape(first_release)} to {escape(latest_release)}.</figcaption></figure>"
    )


def metric_cards(rows):
    return "<div class='key-metrics'>" + "".join(
        f"<dl><dt>{escape(label)}</dt><dd><strong>{escape(value)}</strong></dd>"
        f"<dd class='run-meta'>{escape(detail)}</dd></dl>" for label, value, detail in rows
    ) + "</div>"


def benchmark(state, session, archive, benchmarks=None):
    summary = archive["confirmation_summary"]
    latest_eligible = summary["metrics"]["challenger"].get("eligible", 0)
    if not latest_eligible:
        return "<p>The frozen cohort is awaiting scored articles.</p>"
    labels = ("Reference runtime", "Experimental candidate")
    unresolved, manifest = None, {}
    pending = state.get("pending_confirmation", {})
    if pending.get("confirmation_session") == session["id"]:
        labels = (pending.get("reference_bundle") or labels[0], pending.get("bundle") or labels[1])
        if pending.get("dataset"):
            corpus = TASK / pending["dataset"]
            manifest_path = corpus.with_suffix(".manifest.json")
            if manifest_path.is_file():
                manifest = read_json(manifest_path)
                unresolved = manifest.get("unresolved")
                if not corpus.is_file() or digest(corpus) != manifest.get("sha256"):
                    manifest = {}
    benchmarks = archive.get("common_cohort_benchmarks", {}) if benchmarks is None else benchmarks
    releases = common_cohort_releases(summary, labels, manifest, benchmarks)
    latest_release = next(reversed(releases))
    candidate, basis = releases[latest_release]
    recommended = state.get("recommended_experimental_candidate")
    targeted_release = recommended if recommended not in releases else None
    progress = None
    pending_replay = benchmarks.get(targeted_release, {})
    if (pending_replay.get("status") == "partial" and manifest
            and pending_replay.get("dataset_sha256") == manifest["sha256"]
            and pending_replay.get("reference_release_id") in releases):
        result = pending_replay.get("result", {})
        measured, planned = result.get("records", 0), summary["target"]
        if result.get("target") == planned and 0 < measured < planned:
            progress = measured, planned
    milestones = release_milestones(releases, targeted_release, progress)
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
    latest = benchmarks[latest_release]["result"] if latest_release not in labels else summary
    workwear = latest.get("breakdowns", {}).get("challenger", {}).get("segment/Werkkleding", {})
    if workwear.get("cases"):
        caveat += f" {workwear['cases']:,} of the scored cases are workwear."
    details = "<details><summary>View cumulative trace and exact counts</summary>"
    details += quality_chart(points, labels)
    details += scroll_table(("Measure", *releases), [
        (label, *(ratio(metrics, numerator, denominator) for metrics, _ in releases.values()))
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
    scope = f"<p class='scope'>Metrics for <strong>{escape(latest_release)}</strong> · {escape(basis)}.</p>"
    return milestones + scope + metric_cards(cards) + f"<p class='scope'>{caveat}</p>" + details + "</details>"


def reviewed_runs(archives):
    return [run for _, archive in archives for run in reversed(archive.get("rounds", []))
            if run.get("teacher_review")]


def native_review_coverage(runs, fingerprints):
    """Count committed locators once per source snapshot in complete predeclared reviews."""
    manifests = {}
    for path in sorted((TASK / "experiments/candidates/native").glob("*.json")):
        data = read_json(path)
        if data.get("split") == "teacher_native_review":
            manifests[(data["source_name"], data["id"])] = data
    coverage, sources = {}, {}
    for run in runs:
        review = run.get("native_review", {})
        if (run.get("status") != "measured" or run.get("journal_status", "completed") != "completed"
                or review.get("purpose", "predeclared_provisional_review") != "predeclared_provisional_review"):
            continue
        source = review.get("source")
        manifest = manifests.get((source, review.get("id")), {})
        if not manifest:
            continue
        records = manifest["records"]
        labeled = {locator for locator, entry in records.items() if entry.get("expected")}
        if len(records) != review["records"] or len(labeled) != review["eligible"]:
            continue
        outcomes = [run.get("metrics", {}).get(arm, {}).get("native_teacher", {}) for arm in ARMS]
        if any(arm.get("cases") != len(records) or arm.get("labeled", {}).get("eligible", 0) != len(labeled)
               for arm in outcomes):
            continue
        checksum = manifest.get("source_sha256")
        current = fingerprints.get(f"DirtyInputData/{source}") or sources.get(source, checksum)
        if not checksum or checksum != current:
            continue
        sources[source] = checksum
        reviewed, provisional = coverage.setdefault(source, (set(), set()))
        reviewed.update(records)
        provisional.update(labeled)
    return coverage


def standalone_coverage_table(runs, fingerprints):
    """Present the latest reviewed outcome counts from newest-first runs."""
    rows = {}
    valid_statuses = {"classified", "needs_review", "error", "invalid_input"}
    for run in runs:
        release = run.get("standalone_bundle", {}).get("release_id")
        if not release or not run.get("teacher_review") or run.get("status") not in {"measured", "partial"}:
            continue
        for source, record in run.get("native_coverage", {}).items():
            key = source, release
            checksum = record.get("source_sha256")
            if key in rows or not checksum or checksum != fingerprints.get(f"DirtyInputData/{source}"):
                continue
            processed, expected, identified = (record.get(field) for field in ("processed", "expected", "identified"))
            if (any(type(value) is not int for value in (processed, expected, identified))
                    or not 0 < processed <= expected or not 0 <= identified <= processed):
                continue
            statuses = record.get("statuses", {})
            if (not isinstance(statuses, dict) or statuses.keys() - valid_statuses
                    or any(type(count) is not int or count < 0 for count in statuses.values())
                    or sum(statuses.values()) != processed):
                continue
            complete = record.get("complete")
            if type(complete) is not bool or (complete and processed != expected):
                continue
            errors, invalid = statuses.get("error", 0), statuses.get("invalid_input", 0)
            other = f"{errors:,} / {invalid:,}" if errors or invalid else "—"
            rows[key] = (
                source, release, f"{processed:,} / {expected:,}", f"{identified:,}", f"{statuses.get('classified', 0):,}",
                f"{statuses.get('needs_review', 0):,}", other, "Complete" if complete else "Measured prefix",
            )
    if not rows:
        return ""
    columns = ("Source", "Standalone release", "Processed / expected", "Identified", "Classified", "Needs review",
               "Errors / invalid input", "Scope")
    return (
        "<div class='standalone-coverage' style='overflow-x:auto' tabindex='0'>"
        + table(columns, rows.values()) + "</div>"
        + "<p class='scope'>Classified counts report issued labels. Verified level-4 correctness requires separate reference data.</p>"
    )


def native_exact_comparison(run, before, after, labels):
    """Plot paired exact level-4 results only for a complete provisional cohort."""
    review = run["native_review"]
    eligible = review["eligible"]
    outcomes = (before, after)
    paired = run.get("status") == "measured" and eligible > 0 and all(
        outcome["cases"] == review["records"] and outcome["labeled"].get("eligible") == eligible
        and 0 <= outcome["labeled"].get("correct", 0) <= eligible for outcome in outcomes
    )
    caption = "Exact level-4 matches on the shared provisional cohort" if paired else "Observed exact level-4 matches"
    rows = []
    for outcome, label, arm in zip(outcomes, labels, ("reference", "candidate")):
        metric = outcome["labeled"]
        correct = metric.get("correct", 0)
        value = ratio(metric, "correct", "eligible")
        row = f"<div class='{arm}'><dt>{escape(label)}</dt><dd>{value}</dd>"
        if paired:
            row += (f"<dd class='milestone-track' aria-hidden='true'>"
                    f"<span style='width:{correct / eligible:.3%}'></span></dd>")
        rows.append(row + "</div>")
    return f"<figure class='native-exact'><figcaption>{caption}</figcaption><dl>{''.join(rows)}</dl></figure>"


def matched_native_evidence(comparison):
    """Present a complete broader native comparison from the session receipt."""
    baseline, candidate = (comparison["totals"][arm] for arm in ARMS)
    eligible = candidate["eligible"]
    records = candidate["records"]
    if not eligible or (baseline["eligible"], baseline["records"]) != (eligible, records):
        raise ValueError("The native comparison needs matched counts")
    comparison_run = {"status": "measured", "native_review": {"eligible": eligible, "records": records}}
    labels = tuple(comparison[arm]["release_id"] for arm in ARMS)
    chart = native_exact_comparison(
        comparison_run,
        {"cases": records, "labeled": baseline},
        {"cases": records, "labeled": candidate},
        (f"Baseline · {labels[0]}", f"Experimental candidate · {labels[1]}"),
    )
    breakdown = [
        (panel["label"], panel["challenger"]["records"],
         *(ratio(panel[arm], "correct", "eligible") for arm in ARMS))
        for panel in comparison["panels"].values() if panel.get("label")
    ]
    details = (
        "<details><summary>Exact results by DirtyInput panel</summary>"
        + scroll_table(("Panel", "Articles", *labels), breakdown) + "</details>"
        if breakdown else ""
    )
    groups = ""
    if "group_weighted_exact" in comparison:
        rates = comparison["group_weighted_exact"]
        groups = (f"<p class='scope'>{comparison['sources']:,} exports and "
                  f"{comparison['evaluation_groups']:,} evaluation groups. Group-weighted exact level-4 "
                  f"matched {rates['reference']:.1%} and {rates['challenger']:.1%} across "
                  f"{comparison['eligible_evaluation_groups']:,} provisionally labeled groups.</p>")
    trend = ""
    if continuity := comparison.get("previous_scope_continuity"):
        releases = {label: ({"correct": correct, "eligible": continuity["eligible"]}, None)
                    for label, correct in continuity["releases"].items()}
        trend = (f"<details><summary>Release trend on the same {continuity['records']:,} articles</summary>"
                 + release_milestones(releases, None, None, reference_caption="100% of labeled articles")
                 + "</details>")
    runtime = ""
    if timing := comparison.get("timing", {}).get("native"):
        elapsed = timing["article_total_seconds"]
        gain = 1 - elapsed["challenger"] / elapsed["reference"]
        runtime = (
            f"<p class='scope'>On Apple MPS, summed article processing time across the "
            f"{timing['records']:,} matched articles changed from {elapsed['reference']:.1f} s to "
            f"{elapsed['challenger']:.1f} s ({gain:.1%} less time). The measurement excludes "
            f"model startup. The complete classification output matched on "
            f"{comparison['structured_output_matches']['native']:,} articles.</p>"
        )
    if latency := comparison.get("native_latency"):
        runtime = (
            f"<p class='scope'>Median end-to-end processing time per article on Apple MPS: "
            f"{latency['reference']:.2f} s for the baseline and {latency['challenger']:.2f} s "
            f"for the experimental candidate. Model startup is excluded. "
            f"{escape(comparison.get('native_latency_measurement', ''))}</p>"
        )
    attribution = "The sample measures these releases on the reviewed articles."
    if matched := comparison.get("historical_matches"):
        gained = comparison["exact_changes"]["gained"]
        lost = comparison["exact_changes"]["lost"]
        attribution = (
            f"The reference reproduced the previous status and exact label on "
            f"{matched['status_and_leaf']:,} articles. The experimental candidate added "
            f"{gained:,} correct labels and lost {lost:,} previously correct labels."
        )
    if not comparison.get("historical_matches") and (changes := comparison.get("exact_changes")):
        attribution = (f"The experimental candidate added {changes['gained']:,} correct labels and lost "
                       f"{changes['lost']:,} previously correct labels on this same sample.")
    if scope := comparison.get("scope_audit"):
        attribution = (
            f"The prior measured outputs carry forward after the new review gate matched "
            f"{scope['guard_applies']:,} of {scope['articles']:,} original articles. "
            f"A fresh package comparison verified {scope['fresh_native_pairs']:,} additional native pairs."
        )
    return (
        chart
        + scroll_table(("Measure", *labels), [
            ("Labels issued on eligible articles", *(ratio(arm, "eligible_classified", "eligible")
                                                      for arm in (baseline, candidate))),
            ("Exact level-4 among issued labels", *(ratio(arm, "correct", "eligible_classified")
                                                     for arm in (baseline, candidate))),
            ("Wrong labels on eligible articles", *(ratio(arm, "wrong", "eligible")
                                                    for arm in (baseline, candidate))),
            ("Appropriate review", *(ratio(arm, "appropriate_reviews", "review_controls")
                                      for arm in (baseline, candidate))),
        ])
        + f"<p class='scope'>{records:,} actual articles across {len(comparison['panels'])} sampled panels. "
        f"Exact results use {eligible:,} provisional Teacher references and exclude "
        f"{candidate['unresolved']:,} unresolved references. "
        f"{attribution}</p>"
        + groups + runtime + trend + details
    )


def trained_model_comparison(receipt):
    names = {"reference": "Recommended LFM3", "v8_step354": "LoRA v8 · 354 updates",
             "v9_step384": "Role-contrast LoRA v9 · 384 updates"}
    rows = []
    for key, scores in receipt["totals"].items():
        eligible = scores["eligible"]
        rows.append((names.get(key, key), f"{scores['exact']} / {eligible} · {scores['exact'] / eligible:.1%}",
                     f"{scores['wrong']} / {eligible}",
                     f"{scores['appropriate_reviews']} / {scores['review_controls']}",
                     f"{scores['unresolved_issued']} / {scores['unresolved']}"))
    return (
        scroll_table(("Model", "Exact level-4", "Incorrect labels", "Appropriate review", "Unresolved with a label"), rows)
        + f"<p class='scope'>{len(receipt['panels'])} DirtyInput sources with matched provisional Teacher references. "
        + escape(receipt["decision"]) + "</p>"
    )


def profiled_supplier_inputs(profile, runs, fingerprints=None):
    rows = []
    articles = 0
    for name, source in profile.items():
        checksum = source["sha256"]
        if fingerprints is not None and fingerprints.get(f"DirtyInputData/{name}") != checksum:
            continue
        articles += source["articles"]
        measured = next((run["ingestion"][name] for run in runs
                         if run.get("ingestion", {}).get(name, {}).get("source_sha256") == checksum), None)
        outcome = "Baseline reader available" if source["baseline_route"] == "readable" else "Baseline blocked"
        if measured is not None:
            scope = "complete" if measured.get("complete") else "prefix"
            outcome = f"{measured['identified']:,} identifiers · {scope}"
            if measured.get("errors"):
                outcome += f" · {measured['errors']:,} read errors"
        rows.append((name, source["format"], source["declared_language"], f"{source['articles']:,}",
                     f"{source['groups']:,}", outcome))
    if not rows:
        return ""
    return (
        f"<p><strong>{articles:,} profiled article rows across {len(rows)} exports.</strong> "
        "Exports can repeat articles across languages. These figures describe source structure and ingestion.</p>"
        + scroll_table(("Source", "Format", "Export language", "Article rows", "Groups", "Reader evidence"), rows)
    )


def breadth_evidence(run):
    panels = run.get("panels", {})
    if not panels:
        return ""
    comparisons = (
        ("Level-4 shortlist hits", "shortlist_hits", "eligible"),
        ("Overall exact level-4", "correct", "eligible"),
        ("Exact level-4 among issued labels", "correct", "eligible_classified"),
        ("Labels issued on eligible cases", "eligible_classified", "eligible"),
        ("Appropriate review", "appropriate_abstentions", "ambiguous"),
    )
    rows = []
    for suite, panel in panels.items():
        name = panel.get("label", "New breadth panel" if suite == "breadth" else "Development guard")
        key = "synthetic" if suite == "breadth" else "guard"
        scores = run.get("panel_scores", {}).get(suite)
        results = [scores.get(arm, {}) if scores is not None else
                   run.get("metrics", {}).get(arm, {}).get(key, {}) for arm in ARMS]
        for label, count, total in comparisons:
            rows.append((name, label, *(ratio(item, count, total) for item in results)))
    scope = " · ".join(
        f"{panel['paired']:,}/{panel['target']:,} paired in {escape(suite)} "
        f"({escape(panel.get('evidence_kind', 'synthetic'))}"
        + (f", {panel['unresolved']:,} unscored" if panel.get("unresolved") else "") + ")"
        for suite, panel in panels.items()
    )
    return (
        f"<p>{scope}.</p>"
        + scroll_table(("Panel", "Measure", "Reference", "Challenger"), rows)
    )


def retrieval_evidence(run):
    rows = []
    panels = run.get("retrieval_panels", {})
    for panel, methods in run.get("retrieval_metrics", {}).items():
        evidence = panels.get(panel, {}).get("evidence_kind", "synthetic development")
        for name, scores in methods.items():
            milliseconds = scores.get("median_seconds")
            rows.append((panel, evidence, name, ratio(scores, "leaf_at_8", "eligible"),
                         ratio(scores, "leaf_at_12", "eligible"), ratio(scores, "leaf_at_24", "eligible"),
                         ratio(scores, "family_at_8", "eligible"),
                         f"{milliseconds * 1_000:.1f} ms" if milliseconds is not None else "—"))
    if not rows:
        return ""
    return (
        "<p>Shortlist containment on eligible examples. Native labels are provisional. "
        "Final class decisions have their own measures.</p>"
        + scroll_table(("Panel", "Evidence", "Method", "Leaf at 8", "Leaf at 12", "Leaf at 24", "Family at 8", "Median"), rows)
    )


def supplier_evidence(trial, archives, recommended, fingerprints=None, *, collapse_reviews=False):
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
    cards = []
    for (source, _), results in native.items():
        first = next((r for r in reversed(results)
                      if r["native_review"].get("purpose", "predeclared_provisional_review")
                      == "predeclared_provisional_review"), None)
        replay = next((r for r in results if r["native_review"].get("purpose") == "development_replay"), None)
        if first:
            review = first["native_review"]
            before, after = (first["metrics"][arm]["native_teacher"] for arm in ARMS)
            release = review.get("candidate_label") or first.get("standalone_bundle", {}).get("release_id")
            eligible = review["eligible"]
            chart = native_exact_comparison(first, before, after, (
                review.get("reference_label") or "Earlier policy", release or "Candidate policy",
            ))
            source_records = review.get("source_records") or files.get(source, {}).get("articles")
            source_scope = f" from a {source_records:,}-article export" if source_records else ""
            cards.append(
                f"<article><h3>{escape(source)} · provisional level-4 review</h3>"
                + chart
                + f"<p class='run-meta'>{after['cases']:,} / {review['records']:,} review records processed{source_scope} · "
                f"{after.get('classified', 0):,} / {after['cases']:,} issued · "
                f"{review['records'] - eligible:,} unresolved references.</p>"
                f"The Teacher fixed the provisional labels before evaluation (run {first['round']}).</p></article>"
            )
        if replay:
            before, after = (replay["metrics"][arm]["native_teacher"] for arm in ARMS)
            cases = after["cases"]
            review = replay["native_review"]
            chart = native_exact_comparison(replay, before, after, (
                review.get("reference_label") or "Reference policy", review.get("candidate_label") or "Experimental policy",
            ))
            cards.append(
                f"<article><h3>{escape(source)} · development replay</h3>"
                + chart
                + f"<p>{cases:,} records replayed · {after.get('classified', 0):,} labels issued.</p>"
                f"<p class='run-meta'>Previously reviewed cases reused for tuning (run {replay['round']}).</p></article>"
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
    coverage = native_review_coverage(runs, fingerprints or {})
    reviewed = sum(len(locators) for locators, _ in coverage.values())
    provisionally_labeled = sum(len(locators) for _, locators in coverage.values())
    review_summary = ""
    if reviewed:
        review_summary = (
            f"<p><strong>{reviewed:,} unique articles reviewed · {provisionally_labeled:,} provisionally labeled</strong> "
            f"across {len(coverage)} DirtyInput exports in completed predeclared cohorts.</p>"
        )
    standalone = standalone_coverage_table(runs, fingerprints or {})
    rows = []
    for source, item in files.items():
        if source in coverage:
            measured, labeled = (len(locators) for locators in coverage[source])
            review = f"{measured:,} / {item['articles']:,} reviewed · {labeled:,} provisionally labeled"
        else:
            review = "Level-4 evaluation pending"
        rows.append((source, f"{item['identified']:,} / {item['articles']:,}", review))
    profile = next((archive["source_profile"] for _, archive in archives if archive.get("source_profile")), {})
    inventory = profiled_supplier_inputs(profile, runs, fingerprints)
    reviews = (
        headline + review_summary + (f"<h3>Standalone outcome coverage</h3>{standalone}" if standalone else "")
        + ("<div class='supplier-evidence'>" + "".join(cards) + "</div>" if cards else "")
        + (scroll_table(("DirtyInput export", "Ingested", "Native level-4 evidence"), rows) if rows else "")
    )
    if collapse_reviews:
        reviews = "<details><summary>Supplier trials and review details</summary>" + reviews + "</details>"
    elif inventory and files:
        reviews = "<h3>Earlier native trial</h3>" + reviews
    return (
        inventory + reviews
        + "<p class='evidence-limit'><strong>Independent real level-4 accuracy remains unverified.</strong> "
          "The provisional and broad-type reviews cover a small share of the exports. "
          "Representative coverage across suppliers and product categories remains open.</p>"
    )


def render_index(path, overview, background, headline, live):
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
        f"<body><main><header><div><h1>{TITLE}</h1><p>{escape(headline)}</p></div>"
        f"<nav aria-label='Evaluation links'>{live_link}<a href='#supplier'>DirtyInput evidence</a></nav></header>"
        + sections + "<section><h2>Supporting data and history</h2>" + history + "</section></main></body></html>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
