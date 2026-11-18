"""Render a self-contained, static task dashboard and immutable session reports."""

from html import escape
from pathlib import Path


STYLE = """
:root{color-scheme:light;--ink:#172733;--muted:#4b5d68;--line:#cbd7dd;--accent:#076761;
--surface:#fff;--wash:#f1f5f6}*{box-sizing:border-box}body{margin:0;background:var(--wash);
color:var(--ink);font:16px/1.55 system-ui,sans-serif}main{max-width:1050px;margin:auto;padding:52px 24px}
header{margin-bottom:32px}h1{font-size:clamp(2rem,6vw,3.1rem);line-height:1.1;margin:0 0 14px;letter-spacing:-.045em}
h2{font-size:1.24rem;margin:0 0 14px}p{margin:0 0 12px}section{background:var(--surface);
border:1px solid var(--line);border-radius:12px;padding:22px;margin:16px 0}table{border-collapse:collapse;width:100%;text-align:left}
th,td{border-bottom:1px solid var(--line);padding:9px 12px 9px 0;vertical-align:top;overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}th{color:var(--muted);font-size:.85rem}
.chart{display:grid;gap:12px}.measure{display:grid;grid-template-columns:minmax(9rem,1fr) 2fr 5rem;
gap:10px;align-items:center;font-size:.88rem}meter{width:100%;accent-color:var(--accent)}small{color:var(--muted)}
a{color:var(--accent)}ul{margin:0;padding-left:1.15rem}li+li{margin-top:6px}
"""


def table(columns, rows):
    headings = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in columns)
    data = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{headings}</tr></thead><tbody>{data}</tbody></table>"


def chart(measures):
    bars = []
    for label, value, sample_size in measures:
        if value is None:
            continue
        bars.append(
            f"<div class='measure'><span>{escape(label)}</span>"
            f"<meter min='0' max='1' value='{value:.6f}' aria-label='{escape(label)}'></meter>"
            f"<span>{value:.1%} · {sample_size}</span></div>"
        )
    return "<div class='chart'>" + "".join(bars) + "</div>"


def bullets(items):
    return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"


def render(path, title, summary, sections):
    body = "".join(f"<section><h2>{escape(heading)}</h2>{content}</section>" for heading, content in sections)
    document = (
        f"<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{escape(title)}</title><style>{STYLE}</style><main>"
        f"<header><h1>{escape(title)}</h1><p>{escape(summary)}</p></header>{body}</main></html>\n"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
