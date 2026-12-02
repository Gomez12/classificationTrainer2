"""Summarize reviewed EZ-base sessions without mixing evaluation populations."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import gzip
from html import escape
import json
from pathlib import Path
from string import ascii_uppercase
from zoneinfo import ZoneInfo

from framework.methodology.state import digest, read_json
from framework.reporting.html import bullets, render, table
from quality_history import panel_measurements, render_quality_history

AMSTERDAM = ZoneInfo("Europe/Amsterdam")
TERMINAL = {"completed", "stopped", "paused"}
BENCHMARK = "Full protected PoC · follow-up series"
PROTECTED = "final_broad_protected_scores"
SUPPLIER = "extended_supplier_float32_scores"
CURRENT_SUPPLIER = "bilingual_ifm_scores"
# Panels with a known evidence source and an exact reference label. Format and
# language variants share the same path when counting reach.
SYNTHETIC_PANELS = {
    "confidence_broad_secondary_scores", "family_context_confirmation_scores",
    PROTECTED, "broad_reduced_catalog_scores",
}
SUPPLIER_PANELS = {
    "confidence_native_scores": {"verified_exact"},
    "confidence_secondary_supplier_scores": {"exact"},
    "confidence_hard_native_scores": {"verified_exact"},
    "confidence_real_form_scores": {"exact"},
    "confidence_pasted_fix_scores": {"exact"},
    "native_family_confirmation_scores": {"verified_exact"},
    SUPPLIER: {"verified_exact"},
    "sold_subject_confirmation_scores": {"verified_exact"},
    "sold_subject_reconciled_labels": {"verified_exact"},
    "sold_subject_independent_scores": {"role_boundary_exact"},
    "downloaded_supplier_constraint_scores": {"role_boundary_exact"},
    "native_same_article_format_scores": {"same_supplier_identity"},
    "datanorm_token_confirm_scores": {"abbreviated_source_pair"},
    "supplier_change_workbook_scores": {"abbreviated_source_pair"},
    CURRENT_SUPPLIER: {"abbreviated_source_pair"},
}
LANGUAGES = {"nl": "Nederlands", "en": "Engels", "de": "Duits", "fr": "Frans", "und": "Onbekend"}
OUTCOMES = ("exact", "choice", "review", "shortlist")
SESSION_TOPICS = (
    ("archive-replay", "Brede vergelijking met Teacher-archief"),
    ("breadth-8h", "Dekking van het Teacher-archief"),
    ("breadth-5h", "Dekking van het Teacher-archief"),
    ("breadth-and-quality-7h", "Brede Teacher-meting en verbeterproeven"),
    ("improvement-4h", "Teacher-vergelijking en verbeterproeven"),
    ("acceleration-validation", "Snelheidsproef en brede kwaliteitsmeting"),
    ("gguf-one-hour", "F16 en Q8 op Apple M1"),
    ("confidence", "Confidence en invoer"), ("native-recall", "Leveranciersproef en shortlist"),
    ("direct-catalog", "Catalogusproeven"), ("catalog-completion", "Catalogusdekking aanvullen"),
    ("catalog-breadth", "Catalogusdekking uitbreiden"), ("catalog-coverage", "Catalogusdekking opbouwen"),
    ("poc-followup", "Modelversies vergelijken"), ("breadth-reference", "Breed model valideren"),
    ("broad-fit", "Breed model trainen"), ("robustness", "Robuustheid toetsen"),
    ("expanded-fit", "Uitgebreide fit"), ("all-categories", "Alle categorieën voorbereiden"),
    ("million", "Trainingsset opschalen"), ("golden-scale", "Golden Synthetic uitbreiden"),
    ("hill", "Eerste modelvergelijkingen"), ("30m", "Startmeting"),
)


@dataclass(frozen=True)
class Coverage:
    session: str
    catalog: str
    exact: int
    total: int
    page: str


@dataclass
class Evaluation:
    session: str
    profile: str
    metrics: dict
    branches: dict
    languages: dict


@dataclass
class EvidenceReach:
    current: set = field(default_factory=set)
    earlier: set = field(default_factory=set)

    def counts(self):
        return len(self.current), len(self.earlier - self.current)


def artifact(root, descriptor):
    if not descriptor:
        return None
    path = root / descriptor["path"]
    if path.is_file() and digest(path) == descriptor["sha256"]:
        return path
    legacy = root / "tasks/ezbaseclassification/deliverables/CurrentState"
    if path.parent == legacy and path.suffix == ".html":
        archived = legacy.with_name("Reports") / path.name
        if archived.is_file() and digest(archived) == descriptor["sha256"]:
            return archived
    return None


def trace_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def reviewed_score(task, archive, key, reviewed):
    descriptor = archive.get(key)
    if not descriptor or Path(descriptor["path"]).stem not in reviewed:
        return None, None
    path = artifact(task.parents[1], descriptor)
    return (path.stem, read_json(path)) if path else (None, None)


def matches_preview(task, run, receipt, selected, preview):
    if not preview or receipt.get("confidence_profile") != preview["id"]:
        return False
    journal = task / "experiments/runs" / f"{run}.json"
    return (journal.is_file()
            and read_json(journal).get("inputs", {}).get(selected["path"]) == selected["sha256"])


def reviewed_archive_replays(task, archives, catalog, selection, selected, preview):
    if not preview:
        return
    for session, archive in archives.items():
        replay = archive.get("final", {}).get("archive_replay")
        if not replay or replay["catalog"] != catalog or not replay["eligible"]:
            continue
        for run in archive["runs"]:
            if (run.get("run_status") != "completed" or not run.get("review")
                    or run.get("provenance") != replay["receipt"]):
                continue
            journal = task / "experiments/runs" / f"{run['id']}.json"
            if not journal.is_file():
                continue
            config = read_json(journal)
            if (config.get("catalog") == catalog and config.get("confidence_profile") == preview["id"]
                    and config.get("inputs", {}).get(selected["path"]) == selected["sha256"]
                    and config.get("adapter") == selection.get("reference_checkpoint")):
                yield session, replay
                break


def additional_replay_panel(archives, catalog, checkpoint):
    results = []
    for key, title in (("supplemental_archive_replay", "Aanvullende Teacher-vergelijkingen"),
                       ("reviewed_supplier_replay", "Beoordeelde leveranciersartikelen")):
        for session, archive in reversed(archives.items()):
            data = archive.get("final", {}).get(key)
            if not data or data["catalog"] != catalog or data["checkpoint"] != checkpoint:
                continue
            if key == "supplemental_archive_replay":
                details = table(("Trainingsblootstelling per pad", "F16 exact", "Teacher exact", "Getest"), [
                    (label, exact_text(item["current_exact"], item["eligible"]),
                     exact_text(item["historical_exact"], item["eligible"]), exact_text(item["pairs"], item["available"]))
                    for label, item in (("Zonder positief trainingsvoorbeeld", data["unfitted"]),
                                        ("Met positief trainingsvoorbeeld", data["fitted"]))
                ])
            else:
                details = (
                    f"<p>{number(data['records'])} productgroepen · "
                    f"{exact_text(data['correct'], data['eligible'])} exacte classificaties · "
                    f"{exact_text(data['reviewed'], data['controls'])} terechte reviews.</p>"
                )
            results.append(f"<h3>{title}</h3>{details}<p class='note'>{session_link(session, 'Meting en methode')}</p>")
            break
    return "".join(results)


def backend_replay_panel(archives, catalog, checkpoint):
    for session, archive in reversed(archives.items()):
        data = archive.get("final", {}).get("backend_paired_replay")
        if not data or data["catalog"] != catalog or data["checkpoint"] != checkpoint:
            continue
        scores = data["matched"]
        details = table(("Uitvoer", "Exact niveau 4", "Terechte reviews"), [
            (label, exact_text(scores[key]["correct"], scores[key]["eligible"]),
             exact_text(scores[key]["reviewed"], scores[key]["controls"]))
            for key, label in (("mps", "PyTorch MPS"), ("f16", "F16 GGUF Metal"))
        ])
        return (
            "<h3>F16 GGUF en PyTorch MPS op dezelfde artikelen</h3>"
            f"<p>{exact_text(data['model_forward_pairs'], data['available_pairs'])} archiefartikelen "
            f"met dezelfde prompt en keuzelijst · {number(scores['f16']['eligible_families'])} productfamilies.</p>"
            f"{details}<p class='note'>{session_link(session, 'Meting en methode')}</p>"
        )
    return ""


def numeric_experiment_panel(archives, catalog):
    for session, archive in reversed(archives.items()):
        data = archive.get("final", {}).get("numeric_200_exact_6h")
        if not data or data["locked_settings"]["catalog"] != catalog:
            continue
        confirmation = data["confirmation"]["all"]
        rows = []
        for arm, label in (("original", "Oorspronkelijk model"), ("previous", "Vorige finetuning"),
                           ("candidate", "Nieuwe finetuning")):
            score = confirmation["arms"][arm]
            suggestions = confirmation["review_suggestions"][arm]
            rows.append((label, exact_text(score["correct"], score["eligible"]), score["wrong"],
                         exact_text(score["reviewed"], score["controls"]),
                         exact_text(score["top_ten"], score["eligible"]),
                         exact_text(suggestions["review_with_both_suggestions"], suggestions["controls"])
                         if suggestions else "—"))
        results = table(("Model", "Exact niveau 4", "Fout geclassificeerd", "Terecht in review",
                         "Exacte klasse in top 10", "Review met beide alternatieven"), rows)
        measured = data["verified_group_count"]
        planned = measured + data["unscored_groups"]
        return (
            "<h3>Experimentele finetuning met 200 LanceDB-kandidaten</h3>"
            f"<p>{exact_text(measured, planned)} vooraf geselecteerde productgroepen gemeten op dezelfde "
            f"artikelen en keuzelijsten.</p>{results}"
            f"<p class='note'>{session_link(session, 'Sessieverslag en meetmethode')}</p>"
        )
    return ""


def evidence_reach(task, archives, selection, catalog, selected, preview):
    synthetic, supplier = EvidenceReach(), EvidenceReach()
    matching = set()
    root = task.parents[1]
    if ledger := artifact(root, selection.get("latest_verified_catalog_measurement")):
        proof = read_json(ledger)
        if proof["catalog"] == catalog and (trace := artifact(root, proof.get("per_leaf"))):
            synthetic.earlier.update(row["path"] for row in trace_rows(trace) if row["independent_model"])
    for session, archive in archives.items():
        reviewed = {run["id"] for run in archive["runs"] if run.get("run_status") == "completed" and run.get("review")}
        for key in SYNTHETIC_PANELS | SUPPLIER_PANELS.keys():
            run, receipt = reviewed_score(task, archive, key, reviewed)
            if receipt is None or receipt["catalog"] != catalog:
                continue
            current = matches_preview(task, run, receipt, selected, preview)
            if current:
                matching.add((session, key))
            if trace := artifact(root, receipt.get("accepted")):
                reach = supplier if key in SUPPLIER_PANELS else synthetic
                kinds = SUPPLIER_PANELS.get(key)
                target = reach.current if current else reach.earlier
                target.update(row["expected"] for row in trace_rows(trace)
                              if row.get("expected") and (kinds is None or row["kind"] in kinds))
    return synthetic, supplier, matching


def coverage_history(task, archives):
    """Count distinct observed exact leaves, using the final receipt for a session."""
    checkpoints = {}
    totals = {}
    root = task.parents[1]
    for path in sorted((task / "references").glob("catalog-coverage-*.manifest.json")):
        manifest = read_json(path)
        overall = manifest["overall"]
        catalog = manifest["catalog"]
        total = totals[catalog] = overall["official leaves"]
        exact = overall.get("distinct model exact leaves", overall.get("independent model exact leaves"))
        if exact is not None:
            session = manifest["session"]
            descriptor = manifest["page"]
            page = Path(descriptor["path"])
            if page.name == "catalog-coverage.html":
                date = session.rsplit("-", 1)[-1]
                archived_page = page.with_name(f"catalog-coverage-{date}.html")
                if artifact(root, {**descriptor, "path": archived_page.as_posix()}):
                    page = archived_page
            checkpoints[session] = Coverage(session, catalog, exact, total, page.name)
    for session, archive in archives.items():
        descriptor = archive.get("catalog_exact_final_published") or archive.get("final_catalog_coverage_reconciliation")
        if path := artifact(root, descriptor):
            receipt = read_json(path)
            catalog = receipt["catalog"]
            total = totals.get(catalog)
            exact = receipt["coverage"]["distinct exact choices"]
            if total is not None and 0 <= exact <= total:
                checkpoints[session] = Coverage(session, catalog, exact, total, Path(receipt["page"]["path"]).name)
    return [checkpoints[session] for session in archives if session in checkpoints]


def coverage_changes(checkpoints):
    previous = {}
    for checkpoint in checkpoints:
        before = previous.get(checkpoint.catalog)
        yield checkpoint, None if before is None else checkpoint.exact - before
        previous[checkpoint.catalog] = checkpoint.exact


def outcome(row):
    """Explain each eligible miss using the actual menu and the model's top choice."""
    expected = row.get("expected")
    if not expected:
        return None
    if row.get("prediction") == expected:
        return "exact"
    menu = row["menu"]
    if expected not in menu:
        return "shortlist"
    top = dict(zip(ascii_uppercase, menu)).get(row.get("answer"))
    if (not row.get("prediction") and (row.get("reason") or {}).get("Code") == "ambiguous_product"
            and top == expected):
        return "review"
    return "choice"


def segment_results(rows, names):
    branches, languages = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        kind = outcome(row)
        if kind is None:
            continue
        branch = row["expected"].split("/", 1)[0]
        language = (row.get("fixture_language") or row.get("language") or "und").split("-")[0].lower()
        branches[names.get(branch, branch)][kind] += 1
        languages[LANGUAGES.get(language, language)][kind] += 1
    return dict(branches), dict(languages)


def branch_names(task, catalog):
    folder = task / "references/catalogs"
    preferred = folder / f"{catalog}.json.gz"
    paths = [preferred] if preferred.is_file() else sorted(folder.glob("*.json.gz"))
    labels = {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            nodes = json.load(source)["nodes"]
        labels.update({key: value["nl-NL"] for key, value in nodes.items() if "/" not in key})
    return labels


def evaluation(task, session, archive, key):
    root = task.parents[1]
    path = artifact(root, archive.get(key))
    if path is None:
        return None
    receipt = read_json(path)
    branches, languages = {}, {}
    metrics = receipt["decision_metrics"]
    if trace := artifact(root, receipt.get("accepted")):
        branches, languages = segment_results(trace_rows(trace), branch_names(task, receipt["catalog"]))
        if (sum(map(sum_counts, branches.values())) != metrics["eligible"]
                or sum(row["exact"] for row in branches.values()) != metrics["correct"]):
            raise ValueError(f"Dashboard trace does not reconcile with {path.name}")
    return Evaluation(session, receipt["confidence_profile"], metrics, branches, languages)


def latest_evaluation(task, archives, key, *, matching=None):
    for session, archive in reversed(archives.items()):
        if matching is not None and (session, key) not in matching:
            continue
        if result := evaluation(task, session, archive, key):
            return result
    return None


def sum_counts(counts):
    return sum(counts[key] for key in OUTCOMES)


def ranked(groups):
    return sorted(groups.items(), key=lambda item: (
        -sum(item[1][key] for key in OUTCOMES[1:]), -item[1]["choice"], item[0].casefold(),
    ))


def number(value):
    return f"{value:,}".replace(",", ".")


def percentage(exact, total):
    return f"{exact / total:.1%}".replace(".", ",") if total else "—"


def exact_text(exact, total):
    return f"{number(exact)} / {number(total)}"


def local_time(timestamp):
    return datetime.fromisoformat(timestamp).astimezone(AMSTERDAM)


def topic(session):
    name = session.removeprefix("teacher-")
    return next((label for prefix, label in SESSION_TOPICS if name.startswith(prefix + "-")), session)


def session_link(session, label):
    return f"<a href='session-{escape(session, quote=True)}.html'>{escape(label)}</a>"


def scroll_table(columns, rows):
    return f"<div class='table-wrap' tabindex='0' role='region' aria-label='Meetresultaten'>{table(columns, rows)}</div>"


def folded(label, content):
    return f"<details><summary>{label}</summary>{content}</details>"


def panel(title, content):
    return f"<article class='panel'><h3>{title}</h3>{content}</article>"


def section(key, title, content):
    return f"<section id='{key}'><h2>{title}</h2>{content}</section>"


def stat(label, value, detail, evidence=""):
    return f"<article class='stat'><h3>{label}</h3><strong>{value}</strong><p>{detail}</p>{evidence}</article>"


def reach_bar(reach, catalog_total):
    current, earlier = reach.counts()
    total = current + earlier
    if not total:
        return ""
    share = f" · {percentage(total, catalog_total)} van de catalogus" if catalog_total else ""
    return (
        "<div class='reach'><div class='reach-track' aria-hidden='true'>"
        f"<span style='width:{current / total:.5%}'></span></div>"
        f"<p><b>{number(total)}</b> unieke geteste niveau-4-paden{share}</p>"
        f"<ul><li><span class='key current' aria-hidden='true'></span>"
        f"{number(current)} ({percentage(current, total)}) met huidige versie</li>"
        f"<li><span class='key earlier' aria-hidden='true'></span>"
        f"{number(earlier)} ({percentage(earlier, total)}) alleen eerder getest</li></ul></div>"
    )


def quality_stat(label, result, scope, reach, catalog_total, older=None):
    detail = "Geen bevestigde score voor de huidige versie beschikbaar."
    value = "—"
    if result:
        metrics = result.metrics
        value = exact_text(metrics["correct"], metrics["eligible"])
        detail = f"<b>{percentage(metrics['correct'], metrics['eligible'])} exact</b> · {scope}"
    history = ""
    if older:
        metrics = older.metrics
        history = (f"<p class='prior'>Eerdere proef met ander profiel · "
                   f"{exact_text(metrics['correct'], metrics['eligible'])} exact "
                   f"({percentage(metrics['correct'], metrics['eligible'])}). "
                   f"{session_link(older.session, 'Verslag')}</p>")
    return stat(label, value, detail, reach_bar(reach, catalog_total) + history)


def metric_bar(label, length, value, detail=""):
    return (
        f"<div class='bar-row'><div><span>{label}</span><strong>{value}</strong></div>"
        f"<div class='bar-track' aria-hidden='true'><span style='width:{length:.4%}'></span></div>"
        f"{f'<small>{detail}</small>' if detail else ''}</div>"
    )


def archive_replay_panel(session, replay):
    eligible = replay["eligible"]
    comparisons = (
        ("Huidige preview", replay["current_exact"]),
        ("Eerdere Teacher-uitkomsten", replay["historical_exact"]),
    )
    bars = "".join(metric_bar(label, exact / eligible, percentage(exact, eligible),
                              f"{exact_text(exact, eligible)} exact op niveau 4")
                   for label, exact in comparisons)
    families, family_total = replay["eligible_families"], replay["available_families"]
    runtime_names = {"mps": "PyTorch MPS", "f16-metal": "F16 GGUF Metal"}
    runtimes = replay.get("backend_breakdown", {})
    runtime_table = scroll_table(("Runtime", "Gepaarde artikelen", "Exact niveau 4", "Teacher exact"), [
        (runtime_names.get(name, name), number(score["pairs"]), exact_text(score["current_exact"], score["eligible"]),
         exact_text(score["historical_exact"], score["eligible"]))
        for name, score in runtimes.items()
    ]) if runtimes else ""
    return "<div class='archive-replay'>" + panel("Brede Teacher-vergelijking", (
        f"<p><b>{number(replay['pairs'])} gepaarde Golden Synthetic-voorbeelden</b> uit alle "
        f"{number(replay['eligible_branches'])} hoofdcategorieën. Een review telt als gemist bij een exact referentiepad.</p>"
        f"<div class='bars'>{bars}</div>"
        f"<p><b>{percentage(families, family_total)} van de productfamilies</b> ({exact_text(families, family_total)}) · "
        f"<b>{percentage(eligible, replay['available_exact_paths'])} van de exacte archiefpaden</b> "
        f"({exact_text(eligible, replay['available_exact_paths'])}).</p>"
        f"<p>{exact_text(replay['reviewed_controls'], replay['controls'])} reviewcontroles terecht doorverwezen. "
        "De eerdere uitkomsten gebruikten de toenmalige keuzelijsten en beslisregels. "
        f"{session_link(session, 'Bekijk het sessieverslag')}.</p>"
        f"{runtime_table}"
    )) + "</div>"


def archive_replay_errors(session, replay):
    failures = replay["failure_counts"]
    missed = replay["eligible"] - replay["current_exact"]
    absent = failures.get("exact option absent", 0)
    siblings = failures.get("wrong path with correct level-3 parent", 0)
    exact_reviewed = failures.get("exact was top model choice, referred to review", 0)
    return "<div class='archive-replay'>" + panel("Fouten in de brede Teacher-vergelijking", (
        f"<p>Bij <b>{number(missed - absent)} van de {number(missed)} missers</b> stond de juiste klasse in de keuzelijst. "
        f"{number(siblings)} verkeerde classificaties vielen binnen de juiste niveau-3-familie. "
        f"{number(exact_reviewed)} voorbeelden met de juiste klasse bovenaan gingen alsnog naar review.</p>"
        f"<p>{session_link(session, 'Bekijk de voorbeelden en uitsplitsingen')}.</p>"
    )) + "</div>"


def catalog_panel(checkpoints, sessions, folder):
    if not checkpoints:
        return panel("Catalogusdekking", "<p>Er zijn lokaal geen bruikbare meetpunten.</p>")
    by_version = defaultdict(list)
    for checkpoint, change in reversed(list(coverage_changes(checkpoints))):
        date = local_time(sessions[checkpoint.session]["finished_at"]).strftime("%d-%m %H:%M")
        delta = "" if change is None else f" · {change:+,}".replace(",", ".")
        proof = f" · <a href='{escape(checkpoint.page)}'>Meting</a>" if (folder / checkpoint.page).is_file() else ""
        by_version[checkpoint.catalog].append(metric_bar(
            f"{session_link(checkpoint.session, date)}<small class='bar-meta'>"
            f"{percentage(checkpoint.exact, checkpoint.total)}{delta}{proof}</small>",
            checkpoint.exact / checkpoint.total, number(checkpoint.exact),
        ))
    content = "".join(
        (f"<p class='metadata'>{escape(version)}</p>" if len(by_version) > 1 else "")
        + "<div class='bars'>" + "".join(rows) + "</div>"
        for version, rows in by_version.items()
    )
    return panel("Catalogusdekking per sessie", (
        "<p><a href='catalog-coverage.html'>Actuele catalogusdekking</a></p>"
        "<p>Unieke paden waarvoor ooit een exact antwoord is vastgelegd in catalogusproeven. "
        f"Lokale metingen op {number(checkpoints[-1].total)} paden in de laatste catalogusversie. "
        "Nieuwste meting bovenaan. De toename staat naast elk percentage.</p>" + content
    ))


def benchmark_panel(task, archives, sessions):
    registry = read_json(task / "experiments/quality-history.json")
    benchmark = next((item for item in registry if item["title"] == BENCHMARK), None)
    if benchmark is None:
        return panel("Modelkwaliteit op dezelfde proef", "<p>Geen vergelijkbare metingen beschikbaar.</p>")
    runs = {run["id"]: run for archive in archives.values() for run in archive["runs"]}
    measured = panel_measurements(benchmark, runs)
    session_by_run = {run["id"]: session for session, archive in archives.items() for run in archive["runs"]}
    rows = []
    for comparison in benchmark["runs"]:
        session = session_by_run.get(comparison["id"])
        if session not in sessions:
            continue
        date = local_time(sessions[session]["finished_at"]).strftime("%d-%m %H:%M")
        for model in comparison["versions"].values():
            if model in measured:
                score = measured[model]
                exact = score["correct"]
                total = score["eligible"]
                rows.append(metric_bar(
                    escape(model), exact / total, f"{exact_text(exact, total)} · {percentage(exact, total)}",
                    f"{session_link(session, date)} · {score['wrong']} fout · "
                    f"{total - exact - score['wrong']} in review",
                ))
    comparison_summary = ""
    if len(measured) >= 2:
        first, *_, last = measured.values()
        delta = 100 * (last["correct"] - first["correct"]) / first["eligible"]
        change = f"{delta:+.2f}".replace(".", ",")
        comparison_summary = f"<p class='notice'><strong>{change} procentpunt</strong> van eerste naar laatste modelversie op deze proef.</p>"
    return panel("Modelkwaliteit op dezelfde proef", (
        "<p>Dezelfde 400 classificeerbare Golden Synthetic-artikelen voor alle drie modelversies. "
        "Een artikel dat in review gaat, telt mee als gemiste classificatie.</p>"
        + ("<div class='bars'>" + "".join(rows) + "</div>" if rows else "<p>Geen metingen beschikbaar.</p>")
        + comparison_summary
        + "<p class='note'>De nieuwere brede proef gebruikt andere productfamilies en heeft een eigen score bovenaan.</p>"
    ))


def segment_table(label, rows):
    return scroll_table((label, "Exact", "Keuze¹", "Review²", "Shortlist³"), [
        (name, exact_text(counts["exact"], sum_counts(counts)), counts["choice"], counts["review"], counts["shortlist"])
        for name, counts in rows
    ])


def inference_panel(archives):
    for session, archive in reversed(archives.items()):
        benchmark = archive.get("final", {}).get("inference_benchmark")
        if benchmark:
            break
    else:
        return ""

    def decimal(value):
        return f"{value:.1f}".replace(".", ",")

    seconds = [("p95_case_seconds", "p95 per artikel"), ("conversion_seconds", "MLX-export")]
    extra = [(key, label) for key, label in seconds if any(key in arm for arm in benchmark["arms"])]
    rows = [
        (arm["label"], decimal(arm["cases_per_minute"]), exact_text(arm["correct"], arm["eligible"]),
         *(f"{decimal(arm[key])} s" if key in arm else "—" for key, _ in extra))
        for arm in benchmark["arms"]
    ]
    selected = benchmark.get("selected_backend")
    preference = f"<p><strong>Lokale voorkeur</strong> {escape(selected)}.</p>" if selected else ""
    return panel("Inferentiesnelheid op Apple M1", (
        f"<p>Dezelfde {number(benchmark['cases'])} producten per variant, gemeten na opwarming. "
        f"{session_link(session, 'Bekijk de benchmark')}.</p>"
        + preference
        + scroll_table(("Variant", "Artikelen per minuut", "Exact niveau 4", *(label for _, label in extra)), rows)
    ))


def evidence_note(result, description):
    return f"<p>{description} {session_link(result.session, 'Sessie openen')}.</p>"


def opportunities(protected, supplier):
    if not protected or not protected.branches:
        return "<p>De artikeltrace voor de brede proef is lokaal niet beschikbaar.</p>"
    combined = sum(protected.branches.values(), Counter())
    branch_rows = ranked(protected.branches)
    content = (
        f"<div class='notice'><strong>{combined['choice']} gemist bij modelkeuze · "
        f"{combined['review']} in review met juiste hoogste optie · {combined['shortlist']} ontbrekend in shortlist</strong>"
        "<p>Gebruik modelkeuzefouten voor gerichte trainingsvoorbeelden. Neem de reviewgevallen mee in een aparte "
        "drempelproef met artikelen die terecht in review horen.</p></div>"
        "<p class='note'>¹ Juiste optie beschikbaar, maar fout gekozen of in review zonder juiste hoogste optie. "
        "² Juiste optie bovenaan, alsnog in review wegens ambiguïteit. ³ Juiste optie ontbreekt.</p>"
        + "<div class='columns training-columns'>"
        + panel("Niveau 1", "<p>Gesorteerd op aantal gemiste artikelen. Vul kleine groepen aan met onafhankelijke "
                "leveranciersartikelen voordat je hun score als trainingsdoel gebruikt.</p>"
                + segment_table("Categorie", branch_rows[:6])
                + (folded("Meer gemeten categorieën", segment_table("Categorie", branch_rows[6:]))
                   if len(branch_rows) > 6 else ""))
        + panel("Taal", "<p>De taalsets bevatten verschillende productfamilies. Test dezelfde artikelen per taal "
                "om het effect van taal te meten.</p>" + segment_table("Taal", ranked(protected.languages)))
        + "</div>"
    )
    if supplier and supplier.branches:
        content += folded("Leveranciersproef in detail", (
            evidence_note(supplier, "Echte leveranciersartikelen, gemeten vóór de aanvullende reviewregel voor de rol "
                          "van het product. De tabellen gebruiken artikelen met een geverifieerd EZ-base-pad.")
            + "<div class='columns'>"
            + panel("Niveau 1", segment_table("Categorie", ranked(supplier.branches)))
            + panel("Taal", segment_table("Taal", ranked(supplier.languages))) + "</div>"
        ))
    return content


def session_evidence(task, archive, checkpoints, results):
    root = task.parents[1]
    session = archive["session"]
    if session in checkpoints:
        point, change = checkpoints[session]
        delta = "" if change is None else f" ({change:+,})".replace(",", ".")
        return f"{number(point.exact)} unieke exacte cataloguspaden{delta}"
    if result := results.get(session):
        score = result.metrics
        return f"Brede proef {exact_text(score['correct'], score['eligible'])} exact · {score['reviewed']}/{score['controls']} terecht in review"
    if replay := archive.get("final", {}).get("archive_replay"):
        return (f"{number(replay['pairs'])} gepaarde voorbeelden · "
                f"{exact_text(replay['current_exact'], replay['eligible'])} exact met de huidige preview")
    if path := artifact(root, archive.get("preview_device_comparison")):
        comparison = read_json(path)
        paired = comparison["paired"]
        same = paired["pairs"] - paired.get("changed_prediction", 0)
        return f"CPU–Metal · {exact_text(same, paired['pairs'])} gelijke classificatiepaden of reviews"
    evidence = archive.get("final", {}).get("outcomes", {}).get("evidence", {})
    if path := artifact(root, evidence.get("confidence_live_output_parity")):
        pairs = read_json(path)["pairs"]
        return f"Confidenceprofiel gecontroleerd op {number(pairs)} gepaarde beslissingen"
    if path := artifact(root, evidence.get("independent_extended_native_quality")):
        comparison = read_json(path)
        before, after = comparison["baseline"], comparison["challenger"]
        return f"Proef met uitgebreidere shortlist · {before['correct']} → {after['correct']}/{after['eligible']} exact"
    training = [run for run in archive["runs"] if run.get("training") and run.get("review")]
    return f"{len(training)} beoordeelde trainingsruns" if training else "Zie sessieverslag voor de metingen"


def session_list(task, sessions, archives, checkpoints, protected):
    points = {point.session: (point, change) for point, change in coverage_changes(checkpoints)}
    results = {protected.session: protected} if protected else {}

    def entries(items):
        rows = []
        for session, info in items:
            finished = local_time(info["finished_at"])
            date = finished.strftime("%d-%m %H:%M")
            result = session_evidence(task, archives[session], points, results)
            minutes = round(info["experimental_seconds"] / 60)
            started = local_time(info["started_at"])
            elapsed = round((finished.timestamp() - started.timestamp()) / 60)
            hours, remainder = divmod(elapsed, 60)
            rows.append(
                f"<li><time datetime='{escape(info['finished_at'])}'>{date}</time>"
                f"<div><strong>{session_link(session, topic(session))}</strong>"
                f"<span>{escape(result)}</span></div><small>{hours}:{remainder:02d} uur sessie · "
                f"{minutes} min experimenttijd</small></li>"
            )
        return "<ul class='sessions'>" + "".join(rows) + "</ul>"

    recent = list(reversed(sessions.items()))
    return entries(recent[:8]) + (
        folded(f"{len(recent) - 8} eerdere sessies", entries(recent[8:])) if len(recent) > 8 else ""
    )


def render_dashboard(task, state, progress, path):
    sessions = dict(sorted(
        ((item["id"], item) for item in state["sessions"] if (task / item["evaluation"]).is_file()),
        key=lambda item: item[1]["finished_at"],
    ))
    archives = {session: read_json(task / item["evaluation"]) for session, item in sessions.items()}
    checkpoints = coverage_history(task, archives)
    selection = state.get("model_selection", {})
    selected = selection.get("preview_confidence")
    preview_path = artifact(task.parents[1], selected)
    preview = read_json(preview_path) if preview_path else None
    profile = preview["id"] if preview else ""
    model = selection.get("experimental_recipe", {}).get("label", progress["model"]["id"])
    catalog = preview["catalog_version"] if preview else checkpoints[-1].catalog if checkpoints else None
    latest = next((point for point in reversed(checkpoints) if point.catalog == catalog), None)
    synthetic_reach, supplier_reach, matching = evidence_reach(task, archives, selection, catalog, selected, preview)
    replays = dict(reviewed_archive_replays(task, archives, catalog, selection, selected, preview))
    latest_replay = next(reversed(replays.items()), None)
    root = task.parents[1]
    for replay in replays.values():
        for descriptor in replay.get("decision_receipts", [replay["receipt"]]):
            if receipt := artifact(root, descriptor):
                if trace := artifact(root, read_json(receipt).get("accepted")):
                    synthetic_reach.current.update(row["expected"] for row in trace_rows(trace) if row.get("expected"))
    current_protected = latest_evaluation(task, archives, PROTECTED, matching=matching)
    protected = current_protected or latest_evaluation(task, archives, PROTECTED)
    supplier = latest_evaluation(task, archives, SUPPLIER)
    current_supplier = latest_evaluation(task, archives, SUPPLIER, matching=matching)
    supplier_scope = "Leveranciersartikelen met geverifieerd referentiepad."
    if current_supplier is None:
        current_supplier = latest_evaluation(task, archives, CURRENT_SUPPLIER, matching=matching)
        supplier_scope = "Kleine ifm-proef, geteld per taalversie van hetzelfde artikel (Duits en Engels)."
    active = progress["status"] not in TERMINAL
    release = state.get("stable_release")
    status = "Stabiele release" if release else "Experimentele preview"
    coverage_amount = exact_text(latest.exact, latest.total) if latest else "—"
    coverage_rate = f"<b>{percentage(latest.exact, latest.total)}</b> · " if latest else ""
    catalog_total = latest.total if latest else None
    coverage_stat = stat("Catalogusdekking", coverage_amount,
                         f"{coverage_rate}Cataloguspaden met ooit een exacte uitkomst in catalogusproeven.")
    cards = "".join((
        coverage_stat,
        quality_stat("Synthetische bevestigingsproef", current_protected, "Onafhankelijke bevestiging.",
                     synthetic_reach, catalog_total, protected if not current_protected else None),
        quality_stat("Echte leveranciersartikelen", current_supplier, supplier_scope, supplier_reach, catalog_total,
                     supplier if (supplier and (supplier.session, SUPPLIER) not in matching) else None),
    ))
    confirmation = ""
    latest_confirmed = next((session for session in reversed(sessions)
                             if session in replays or any(result and result.session == session
                                    for result in (current_protected, current_supplier))), None)
    if latest_confirmed:
        date = local_time(sessions[latest_confirmed]["finished_at"]).strftime("%d-%m-%Y")
        confirmation = f"<p class='note'>Laatste kwaliteitsmeting {session_link(latest_confirmed, date)}.</p>"
    replay_result = archive_replay_panel(*latest_replay) if latest_replay else ""
    checkpoint = selection.get("reference_checkpoint")
    additional_replays = additional_replay_panel(archives, catalog, checkpoint)
    backend_replays = backend_replay_panel(archives, catalog, checkpoint)
    numeric_experiment = numeric_experiment_panel(archives, catalog)
    overview = (
        f"{confirmation}{replay_result}<div class='stats'>{cards}</div>"
        "<p class='note overview-note'>De scores gelden voor de genoemde proeven. "
        "De balken tellen elk getoetst niveau-4-pad één keer binnen de beschikbare, beoordeelde meetdata. "
        "Bij leveranciersartikelen tellen alleen bevestigde referentiepaden mee.</p>"
        f"{numeric_experiment}{additional_replays}{backend_replays}"
    )
    if not latest_replay and (replay_path := state["datasets"].get("protected_catalog_replay")):
        replay_file = task / replay_path
        if replay_file.is_file():
            replay = read_json(replay_file)
            if replay["catalog"] == catalog:
                overview += (
                    f"<p class='note overview-note'><b>{number(replay['frozen_reference_paths'])} historische referentiepaden</b>"
                    " met bevroren artikeltekst staan klaar voor een nieuwe meting met de huidige versie.</p>"
                )
    panel_content = catalog_panel(checkpoints, sessions, path.parent) + benchmark_panel(task, archives, sessions)
    training = opportunities(protected, supplier)
    if protected:
        metrics = protected.metrics
        training_intro = (
            f"Brede proef met {metrics['records']} onafhankelijke productfamilies. "
            f"Hieronder staan de {metrics['eligible']} artikelen met een exact referentiepad. "
            f"Alle {metrics['controls']} aparte reviewcontroles gingen terecht in review."
            if metrics["reviewed"] == metrics["controls"] else
            f"Brede proef met {metrics['eligible']} classificeerbare artikelen. "
            f"{metrics['reviewed']}/{metrics['controls']} reviewcontroles gingen terecht in review."
        )
        training = evidence_note(protected, training_intro) + training
    if latest_replay:
        training = archive_replay_errors(*latest_replay) + training
    technical = f"<p>Taakversie {escape(state['task_version'])} · Framework {escape(state['framework_version'])}</p>"
    if profile:
        technical += f"<p>Previewprofiel <code>{escape(profile)}</code></p>"
    if release:
        technical += f"<p>Release {escape(str(release))}</p>"
    if steps := selection.get("reference_checkpoint", {}).get("steps"):
        technical += f"<p>Geselecteerde adapter na {number(steps)} trainingsstappen.</p>"
    if pending := state.get("next_steps"):
        technical += "<h3>Openstaande acties</h3>" + bullets(pending)
    if limitations := state.get("known_problems"):
        technical += "<h3>Bekende beperkingen</h3>" + bullets(limitations)
    live = ""
    if active:
        running = progress.get("current") or {}
        elapsed = sum(run.get("elapsed_seconds", 0) for run in progress["runs"])
        labels = {"running": "Run actief", "awaiting_review": "Wacht op Teacher-review", "ready": "Klaar voor de volgende run"}
        label = labels.get(progress["status"], "Sessie actief")
        updated = local_time(progress["updated_at"]).strftime("%d-%m %H:%M")
        live = (
            f"<aside class='notice'><strong>{label}</strong><p>{escape(progress['phase'])} · "
            f"{len(progress['runs'])} afgeronde runs · {round(elapsed / 60)} min experimenttijd. "
            f"Laatste update {updated}. "
            f"{session_link(progress['session'], 'Actief sessieverslag')}.</p>"
        )
        recent_metrics = (run.get("hill_metrics", {}) for run in (running, *reversed(progress["runs"])))
        breadth = max(recent_metrics, key=lambda metrics: metrics.get("cumulative_pairs", 0))
        if "cumulative_pairs" in breadth:
            paths = (f"{number(breadth['cumulative_exact_paths'])} geteste niveau-4-paden · "
                     if "cumulative_exact_paths" in breadth else "")
            live += (f"<p>{number(breadth['cumulative_pairs'])} vergelijkingen · "
                     f"{paths}{number(breadth['cumulative_exact_families'])} geteste productfamilies in totaal.</p>")
        if fit := running.get("training"):
            live += table(("Training", "Waarde"), fit.items())
        live += "</aside>"
    style = Path(__file__).with_name("teacher_dashboard.css").read_text(encoding="utf-8")
    nav = ("<nav aria-label='Onderdelen'><a href='#huidig'>Huidige status</a>"
           "<a href='#voortgang'>Voortgang</a><a href='#sessies'>Sessies</a><a href='#training'>Trainingskansen</a>")
    if (path.parent / "model-comparisons.html").is_file():
        nav += "<a href='model-comparisons.html'>Meetarchief</a>"
    nav += "</nav>"
    refresh = "<meta http-equiv='refresh' content='10'>" if active else ""
    body = (
        "<header><span class='status'>" + status + "</span><h1>EZ-base classificatie</h1>"
        f"<p class='model'>Geselecteerd model · {escape(model)}</p>{nav}</header>{live}"
        + section("huidig", "Huidige status", overview)
        + section("voortgang", "Voortgang over tijd",
                  inference_panel(archives) + f"<div class='columns'>{panel_content}</div>")
        + section("sessies", "Eerdere sessies", session_list(task, sessions, archives, checkpoints, protected))
        + section("training", "Waar is verbetering te halen?", training)
        + folded("Versies en openstaande acties", technical)
    )
    document = (
        "<!doctype html><html lang='nl'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"{refresh}<title>EZ-base Classificatie · Voortgang</title><style>{style}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )
    draft = path.with_suffix(".tmp")
    draft.write_text(document, encoding="utf-8")
    draft.replace(path)


def render_comparisons(task, state, progress, path):
    """Keep the detailed historical view available outside the main dashboard."""
    content = render_quality_history(task, state, progress)
    draft = path.with_suffix(".tmp")
    render(draft, "EZ-base model comparisons", "Historical evaluation panels and dataset coverage.", [
        ("Dashboard", "<p><a href='index.html'>Terug naar het dashboard</a></p>"),
        ("Evidence by evaluation panel", content),
    ])
    draft.replace(path)
