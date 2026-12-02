"""Audit exact text and group separation for the selected adapter ancestry."""

import argparse
from collections import defaultdict
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json

from five_supplier_screen import normalize, records


TASK = ROOT / "tasks/translation"
SESSION = TASK / "assets/sessions/teacher-translation-5h-20261202"
LANGUAGES = ("nl", "fr", "en", "de")


def ancestry(stage):
    parents, files = [], set()
    while stage not in ("fresh", "expanded"):
        if stage in parents:
            raise ValueError("Invalid adapter ancestry")
        run = read_json(SESSION / f"{stage}.json")
        parents.append(stage)
        for relative in run["fit_files"]:
            path = ROOT / relative
            if not path.is_relative_to(TASK) or digest(path) != run["inputs"].get(relative):
                raise ValueError(f"Changed training artifact: {relative}")
            files.add(path)
        stage = run["parent"]
    if stage == "expanded":
        source = TASK / "datasets/syntheticdata"
        files.update(source / name for name in ("technical-v1.tsv", "technical-expansion-v1.tsv"))
    return parents, files


def fields(row):
    if "source" in row and "text" in row:
        yield row["source"], row["text"]
    elif "sourcelanguage" in row:
        yield row["sourcelanguage"], row["text"]
        yield row["targetlanguage"], row["reference"]
        if row.get("negative_reference"):
            yield row["targetlanguage"], row["negative_reference"]
    else:
        for language in LANGUAGES:
            if row.get(language):
                yield language, row[language]


def indexes(files):
    text, groups = defaultdict(set), defaultdict(set)
    for path in files:
        location = path.relative_to(ROOT).as_posix()
        for row in records(path):
            groups[row["group"]].add(location)
            for language, value in fields(row):
                text[language, normalize(value)].add(location)
    return text, groups


def check(panels, text, groups):
    evidence = {}
    for path in panels:
        same_groups = {}
        exact = {}
        for row in records(path):
            group = row["group"]
            if group in groups:
                same_groups[group] = sorted(groups[group])
            for lang, value in fields(row):
                hits = text.get((lang, normalize(value)))
                if hits:
                    exact[f"{group}/{lang}"] = sorted(hits)
        evidence[path.relative_to(ROOT).as_posix()] = {"groups": same_groups, "normalized_exact": exact}
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    args = parser.parse_args()
    if not args.candidate.replace("-", "").isalnum():
        raise ValueError("Invalid candidate identifier")
    panels = [path.resolve() for path in args.panel]
    if any(not path.is_relative_to(TASK) for path in panels):
        raise ValueError("Confirmation sources must remain inside the translation task")
    parents, data = ancestry(args.candidate)
    results = check(panels, *indexes(data))
    write_json(args.output, {"candidate": args.candidate, "lineage": parents, "panels": results})
    for panel, found in results.items():
        print(Path(panel).name, {name: len(items) for name, items in found.items()})


if __name__ == "__main__":
    main()
