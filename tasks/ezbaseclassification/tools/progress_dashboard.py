"""Render the single-page EZ-base training and evaluation dashboard."""

from datetime import datetime
from html import escape
import json
from pathlib import Path
from string import Template
from urllib.parse import quote

from framework.methodology.state import read_json
from quality_history import panel_measurements
from teacher_dashboard import (
    TERMINAL, artifact, coverage_history, exact_text as fraction, local_time, number, reviewed_archive_replays,
)

NUMERIC_LABELS = {"original": "Context 912", "previous": "Varianttraining", "candidate": "Reviewtraining"}
CONTINUATION_LABELS = {"previous": "Variantcheckpoint", "candidate": "Verdere finetuning"}


def date_label(value):
    date = local_time(value)
    months = ("jan", "feb", "mrt", "apr", "mei", "jun", "jul", "aug", "sep", "okt", "nov", "dec")
    return f"{date.day} {months[date.month - 1]}"


def percent(count, total, digits=1):
    return f"{100 * count / total:.{digits}f}%".replace(".", ",")


def report_link(folder, name, label):
    path = folder / name
    if not path.is_file():
        return ""
    return f'<a href="../Reports/{quote(name)}">{escape(label)}</a>'


def bar(label, count, total, *, accent=False):
    style = " accent" if accent else ""
    return (
        f'<div class="bar-row{style}"><span>{escape(label)}</span>'
        f'<div class="bar-track" aria-hidden="true"><i style="width:{count / total:.2%}"></i></div>'
        f'<strong>{fraction(count, total)}</strong></div>'
    )


def metric(label, value, caption):
    return (
        f'<div class="metric"><span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong><small>{escape(caption)}</small></div>'
    )


def matched_quality(task, archives):
    registry = read_json(task / "experiments/quality-history.json")
    panel = next(item for item in registry if item["title"] == "Full protected PoC · follow-up series")
    runs = {run["id"]: run for archive in archives.values() for run in archive["runs"]}
    return panel_measurements(panel, runs)


def quality_chart(measurements, selected, report):
    if not measurements:
        return '<p class="note">De eerste herhaalde kwaliteitsmeting volgt na validatie.</p>'
    total = next(iter(measurements.values()))["eligible"]
    bars = "".join(
        bar(label, result["correct"], total, accent=label == selected)
        for label, result in measurements.items()
    )
    return (
        f'<p class="note">Trainingsvolgorde · {number(total)} vaste niveau-4-referenties</p>'
        f'<div class="bars">{bars}</div><p class="caption">{report}</p>'
    )


def timeline(points, source_folder, limit=None):
    if len(points) < 2:
        return '<p class="note">De eerste gedocumenteerde meting volgt.</p>'
    maximum = limit or max(point["value"] for point in points)
    payload = escape(json.dumps({"points": points, "max": maximum}, ensure_ascii=False), quote=True)
    records = "".join(
        f'<tr><td>{escape(point["label"])}</td><td>{number(point["value"])}'
        f'</td><td>{report_link(source_folder, point["report"], "Bron") if point["report"] else "Projectstart"}</td></tr>'
        for point in points
    )
    return (
        f'<div class="timeline" data-history="{payload}">'
        '<canvas aria-hidden="true"></canvas><output aria-live="polite"></output>'
        f'<input type="range" min="0" max="{len(points) - 1}" value="{len(points) - 1}" aria-label="Meetmoment">'
        '</div><details class="chart-details"><summary>Meetpunten en bronnen</summary>'
        f'<table><thead><tr><th>Datum</th><th>Cumulatief</th><th>Verslag</th></tr></thead><tbody>{records}</tbody></table></details>'
    )


def point(when, value, report="", *, start=False):
    label = date_label(when)
    return {
        "time": datetime.fromisoformat(when).timestamp(),
        "label": f"{label} · start" if start else f"{label} · {local_time(when):%H:%M}",
        "value": value, "report": report,
    }


def numeric_chart(all_scores, labels, suggestions_field="review_suggestions", *, show_wrong=False):
    arms = all_scores["arms"]
    suggestions = all_scores[suggestions_field]
    charts = []
    second_metric = ("Foute automatische keuzes", "wrong", "eligible", arms) if show_wrong else (
        "Juiste klasse in de top tien", "top_ten", "eligible", arms
    )
    for title, field, denominator, scores in (
        ("Exact automatisch", "correct", "eligible", arms),
        second_metric,
        ("Terecht review met beide opties", "review_with_both_suggestions", "controls", suggestions),
    ):
        sample = scores["previous"].get(denominator, 0)
        if not sample:
            continue
        preferred = min if field == "wrong" else max
        winner = preferred(scores[key][field] for key in labels)
        bars = "".join(bar(label, scores[key][field], sample, accent=scores[key][field] == winner)
                       for key, label in labels.items())
        charts.append(f'<section class="numeric-chart"><h3>{title}</h3>{bars}</section>')
    return f'<div class="numeric-grid">{"".join(charts)}</div>'


def continuation_panel(data, link):
    results = data["confirmation"]["all"]
    measured = data["verified_group_count"]
    planned = measured + data["unscored_groups"]
    paired = data["paired_exact"]
    return (
        '<section class="panel numeric"><div class="section-head"><div>'
        '<h2>Verder trainen vanaf het variantcheckpoint</h2>'
        f'<p>{fraction(measured, planned)} nieuwe productgroepen in de vaste vergelijking</p></div>{link}</div>'
        f'{numeric_chart(results, CONTINUATION_LABELS, "suggestions", show_wrong=True)}'
        f'<p class="caption">De trainingssessie bereikte {number(data["fit_unique_groups"])} unieke productgroepen. '
        f'De verdere finetuning verbeterde {paired["gains"]} exacte uitkomsten en verloor {paired["losses"]} '
        'uitkomsten die eerder exact waren.</p></section>'
    )


def training_notes(quality, numeric):
    notes = []
    if "Breadth LoRA 8810" in quality and "Context LoRA 912" in quality:
        early, context = (quality[key] for key in ("Breadth LoRA 8810", "Context LoRA 912"))
        notes.append((
            "Trainen op productrol en context",
            f"De Context 912-finetuning bracht exacte niveau-4-indelingen op dezelfde set van "
            f"{fraction(early['correct'], early['eligible'])} naar {fraction(context['correct'], context['eligible'])}. "
            f"Foute automatische keuzes daalden van {early['wrong']} naar {context['wrong']}.",
        ))
    if numeric:
        scores = numeric["confirmation"]["all"]
        original, previous, candidate = (scores["arms"][key] for key in ("original", "previous", "candidate"))
        old, new = (scores["review_suggestions"][key] for key in ("previous", "candidate"))
        notes.extend((
            (
                "Verwante varianten laten concurreren",
                f"De varianttraining bracht de exacte uitkomst op het vaste 200-kandidatenpanel "
                f"van {original['correct']} naar {fraction(previous['correct'], previous['eligible'])}. "
                f"Het aantal foute automatische keuzes nam toe van {original['wrong']} naar {previous['wrong']}.",
            ),
            (
                "Geldige alternatieven expliciet aanleren",
                f"Reviewtraining bracht terecht review met beide opties van {old['review_with_both_suggestions']} "
                f"naar {fraction(new['review_with_both_suggestions'], new['controls'])}. "
                f"Exacte automatische indelingen daalden tegelijk van {previous['correct']} naar {candidate['correct']}.",
            ),
        ))
    return "".join(f'<div class="lesson"><h3>{escape(title)}</h3><p>{escape(body)}</p></div>' for title, body in notes)


def render_progress_dashboard(task, state, progress, path):
    sessions = sorted((item for item in state["sessions"] if (task / item["evaluation"]).is_file()),
                      key=lambda item: item["finished_at"])
    indexed = {item["id"]: item for item in sessions}
    archives = {key: read_json(task / item["evaluation"]) for key, item in indexed.items()}
    source_folder = path.parent.parent / "Reports"
    selection = state.get("model_selection", {})
    recipe = selection.get("experimental_recipe") or {}
    preview_file = artifact(task.parents[1], selection.get("preview_confidence"))
    preview = read_json(preview_file) if preview_file else None
    catalog = preview["catalog_version"] if preview else progress.get("catalog")
    coverage = [entry for entry in coverage_history(task, archives) if entry.catalog == catalog]
    replays = list(reviewed_archive_replays(task, archives, catalog, selection, selection.get("preview_confidence"), preview))
    quality = matched_quality(task, archives)
    numeric_entry = next(
        ((sid, item["final"]["numeric_200_exact_6h"]) for sid, item in reversed(archives.items())
         if item.get("final", {}).get("numeric_200_exact_6h")),
        None,
    )
    numeric = numeric_entry[1] if numeric_entry else None
    continuation_entry = next(
        ((sid, item["final"]["numeric_variant_continuation"]) for sid, item in reversed(archives.items())
         if item.get("final", {}).get("numeric_variant_continuation")),
        None,
    )
    context = quality.get("Context LoRA 912")
    last = sessions[-1] if sessions else None
    start = point(sessions[0]["started_at"], 0, start=True) if sessions else None
    coverage_points = [start] if start else []
    coverage_points.extend(point(indexed[entry.session]["finished_at"], entry.exact, entry.page) for entry in coverage)
    replay_points = [start] if start else []
    replay_points.extend(point(indexed[sid]["finished_at"], replay["pairs"], f"session-{sid}.html")
                         for sid, replay in replays)

    current_model = recipe.get("label") or progress.get("model", {}).get("id", "Nog te selecteren")
    selected = "Context LoRA 912" if recipe.get("checkpoint", {}).get("steps") == 912 else current_model
    model_card = metric("Geselecteerde preview", selected,
                        f'{percent(context["correct"], context["eligible"], 2)} exact op de vaste testset'
                        if selected == "Context LoRA 912" and context else current_model)
    cards = [model_card]
    if coverage:
        latest = coverage[-1]
        cards.append(metric("Catalogusdekking", percent(latest.exact, latest.total),
                            f"{fraction(latest.exact, latest.total)} paden ooit exact gekozen"))
    if continuation_entry:
        review = continuation_entry[1]["confirmation"]["all"]["suggestions"]["candidate"]
        if review.get("controls"):
            cards.append(metric("Laatste finetuning", fraction(review["review_with_both_suggestions"], review["controls"]),
                                "Terecht review én beide passende opties"))
    elif numeric:
        review = numeric["confirmation"]["all"]["review_suggestions"]["candidate"]
        cards.append(metric("Nieuwste reviewtraining", fraction(review["review_with_both_suggestions"], review["controls"]),
                            "Terecht review én beide passende opties"))
    active = progress["status"] not in TERMINAL
    live = ""
    if active:
        phase = progress.get("phase") or progress["status"]
        live_report = report_link(source_folder, "session-{}.html".format(progress["session"]), "Lopend verslag")
        counters = (progress.get("current") or {}).get("hill_metrics", {})
        live_count = ""
        for key, label in (("new training families", "getrainde productgroepen"),
                           ("paired cases", "vergeleken productgroepen"),
                           ("frozen cases", "vastgelegde voorbeelden")):
            if key in counters:
                live_count = f'<span>{number(counters[key])} {label}</span>'
                break
        live = (f'<aside class="live"><strong>Teacher-sessie actief</strong><span>{escape(phase)}</span>'
                f'{live_count}{live_report}</aside>')
    numeric_body = ""
    if numeric:
        test = numeric["confirmation"]
        native = test.get("verified_supplier_additional_confirmation", {})
        arms = test["all"]["arms"]
        best_key = max(NUMERIC_LABELS, key=lambda key: arms[key]["correct"])
        best = arms[best_key]
        native_best = native.get("arms", {}).get(best_key)
        qualifier = f" · {native['groups']} geverifieerde leveranciersartikelen" if native else ""
        native_caption = f" Op echte leveranciersartikelen gaf die versie {fraction(native_best['correct'], native_best['eligible'])} exact." if native_best else ""
        training_groups = numeric.get("fit_unique_groups")
        training_caption = f' Voor deze vergelijking is getraind op {number(training_groups)} unieke productgroepen over vier fits.' if training_groups else ""
        link = report_link(source_folder, f"session-{numeric_entry[0]}.html", "Verslag van de bevestigingsproef")
        numeric_body = (
            f'<section class="panel numeric" id="kandidaten"><div class="section-head"><div>'
            '<h2>Training met 200 kandidaten</h2>'
            f'<p>{number(test["all"]["groups"])} onafhankelijke productgroepen{qualifier}</p></div>{link}</div>'
            f'{numeric_chart(test["all"], NUMERIC_LABELS)}'
            f'<p class="caption"><strong>{NUMERIC_LABELS[best_key]} gaf de meeste exacte indelingen</strong> '
            f'({fraction(best["correct"], best["eligible"])}).{native_caption}{training_caption}</p></section>'
        )
    if continuation_entry:
        sid, continuation = continuation_entry
        link = report_link(source_folder, f"session-{sid}.html", "Verslag van de volgende finetuning")
        numeric_body += continuation_panel(continuation, link)

    final = progress.get("final", {})
    supplier_confirmation = final.get("confirmation_metrics", {}).get("original_supplier", {}).get("metrics", {})
    baseline = supplier_confirmation.get("baseline")
    selected_policy = supplier_confirmation.get("two_order")
    if baseline and selected_policy:
        width = state["teacher_candidate_policy"]["candidate_count"]
        breadth = final["breadth"]
        report = report_link(source_folder, f"session-{progress['session']}.html", "Volledig sessieverslag")
        numeric_body = (
            '<section class="panel numeric"><div class="section-head"><div>'
            f'<h2>Laatste bevestiging met {number(width)} kandidaten</h2>'
            f'<p>{number(selected_policy["eligible"])} originele leveranciersartikelen</p></div>{report}</div>'
            '<div class="bars">'
            + bar("Eén beoordeling", baseline["correct"], baseline["eligible"])
            + bar("Twee beoordelingen", selected_policy["correct"], selected_policy["eligible"], accent=True)
            + '</div>'
            f'<p class="caption">Foute indelingen daalden van {number(baseline["wrong"])} naar '
            f'{number(selected_policy["wrong"])}. De sessie trainde op {number(breadth["families"])} '
            f'verschillende productfamilies in {number(breadth["branches"])} catalogustakken.</p></section>'
            + numeric_body
        )

    next_steps = (
        '<p><strong>Start bij de beste varianttraining.</strong> Train verder op verwante klassen die het model '
        'verwisselt, met voorbeelden waarin materiaal, maat of uitvoering het juiste niveau-4-pad bepaalt.</p>'
        '<p><strong>Voeg reviewvoorbeelden toe met beide geldige opties.</strong> Meng ze met eerdere exacte voorbeelden '
        'en varieer de positie van de juiste klasse. Bevestig de winst op nieuwe, afgeschermde productfamilies, '
        'met aparte cijfers voor foute automatische keuzes en bruikbare reviewsuggesties.</p>'
        if numeric else '<p>Bevestig de volgende finetuning op een vaste onafhankelijke testset.</p>'
    )
    archive_summary = ""
    if replays:
        latest_replay = replays[-1][1]
        archive_summary = (
            f'<p class="caption"><strong>{number(latest_replay["pairs"])} artikelen opnieuw beoordeeld.</strong> '
            f'De preview koos {fraction(latest_replay["current_exact"], latest_replay["eligible"])} exacte paden '
            'bij artikelen met een referentiepad.</p>'
        )
    coverage_total = coverage[-1].total if coverage else None
    recent_report = (report_link(source_folder, Path(last["report"]).name, "Laatste sessieverslag")
                     if last and last.get("report") else "")
    template = Template(Path(__file__).with_name("progress_dashboard.html").read_text(encoding="utf-8"))
    html = template.substitute(
        refresh='<meta http-equiv="refresh" content="15">' if active else "",
        updated=escape(local_time(last["finished_at"]).strftime("%d-%m-%Y") if last else "—"),
        status="Stabiele release" if state.get("stable_release") else "Experimentele preview",
        model_id=escape(current_model), live=live, cards="".join(cards),
        quality=quality_chart(quality, selected, report_link(
            source_folder, "session-teacher-poc-followup-4-of-4-20261125.html", "Verslag vaste bevestigingstest"
        )),
        lessons=training_notes(quality, numeric),
        next_steps=next_steps, numeric=numeric_body,
        coverage=timeline(coverage_points, source_folder, coverage_total),
        replays=timeline(replay_points, source_folder), archive_summary=archive_summary,
        recent_report=recent_report,
        archive_link=report_link(source_folder, "index.html", "Oorspronkelijk meetarchief"),
        task_version=escape(state["task_version"]), framework_version=escape(state["framework_version"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
