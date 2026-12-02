"""Load reviewed German terms for optional ETIM candidate prompts and retrieval."""

from runtime.class_names import localized_catalogs, read_class_names
from runtime.decisions import CLASS_LIMIT, compact
from tools.retrieval_session import checksum, title


def load(spec, catalogs):
    path = spec["path"]
    if checksum(path) != spec["sha256"]:
        raise ValueError("German class lexicon changed")
    classes = {key for catalog in catalogs.values() for key in catalog["Class"]}
    entries = read_class_names(path)
    if unknown := entries.keys() - classes:
        raise ValueError(f"Unknown German class codes: {sorted(unknown)}")
    terms = {code: [compact(term) for term in row["search_terms"].split("|")] for code, row in entries.items()}
    return localized_catalogs(catalogs, entries), terms


def adjusted_menu(row, catalog, terms, include_title_hits):
    normal = row["menus"]["baseline"]
    if not include_title_hits or row["locale"].lower().split("-")[0] != "de":
        return normal
    text = " " + compact(title(row["evidence"])) + " "
    matches = {}
    for code, aliases in terms.items():
        if code not in catalog["Class"]:
            continue
        for alias in aliases:
            marker = " " + alias + " "
            start = text.find(marker)
            if 0 <= start <= 85 and not text[:start].rstrip().endswith((" für", " passend zu", " zubehör zu")):
                matches[code] = max(matches.get(code, 0), len(alias))
    preferred = sorted(matches, key=lambda key: (-matches[key], key))
    return list(dict.fromkeys([*preferred[:4], *normal]))[:CLASS_LIMIT]
