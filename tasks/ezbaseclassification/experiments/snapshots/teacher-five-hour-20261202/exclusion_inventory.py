"""Inventory bounded supplier text for explicit exclusion-role wording."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

from framework.methodology.state import digest, read_json, write_json
from teacher_wide_role_stress import SEPARATELY

CHUNK = 2 * 1024 * 1024
LIMIT = 28 * 1024 * 1024
ROLE_WORDING = {f"tested-{lang}": (caption,) for lang, caption in SEPARATELY.items()}
ROLE_WORDING.update({
    "other-de": ("nicht im Lieferumfang enthalten", "nicht mitgeliefert", "Lieferung ohne"),
    "other-nl": ("niet meegeleverd", "niet inbegrepen", "wordt apart geleverd"),
    "other-en": ("not included", "sold separately", "not supplied"),
    "other-fr": ("non compris", "non fourni", "vendu séparément"),
})
NEEDLES = {
    key: {variant.encode(coding).lower() for variant in choices for coding in ("utf-8", "cp1252")}
    for key, choices in ROLE_WORDING.items()
}


def scan(stream, remaining, counts):
    previous = b""
    consumed = 0
    while consumed < remaining and (raw := stream.read(min(CHUNK, remaining - consumed))):
        sample = previous + raw.lower()
        boundary = len(previous)
        for name, needles in NEEDLES.items():
            for needle in needles:
                counts[name] += sample.count(needle, max(0, boundary - len(needle) + 1))
        previous = sample[-160:]
        consumed += len(raw)
    return consumed


def scan_file(path):
    suffix = path.suffix.lower()
    counts = Counter()
    consumed = 0
    if suffix in {".xml", ".txt", ".csv", ".001"}:
        with path.open("rb") as stream:
            consumed = scan(stream, LIMIT, counts)
    elif suffix in {".zip", ".xlsx"}:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                name = entry.filename.casefold()
                if consumed >= LIMIT:
                    break
                if suffix == ".xlsx" and not (name == "xl/sharedstrings.xml" or
                                               name.startswith("xl/worksheets/sheet") and name.endswith(".xml")):
                    continue
                if suffix == ".zip" and not name.endswith((".xml", ".txt", ".tsv", ".csv")):
                    continue
                if entry.flag_bits & 1 or entry.is_dir():
                    continue
                with archive.open(entry) as stream:
                    consumed += scan(stream, LIMIT - consumed, counts)
    return {key: value for key, value in counts.items() if value}, consumed


def main():
    started = perf_counter()
    directory = Path("assets/sessions/teacher-five-hour-20261202/21-native-exclusion-inventory")
    intake = read_json(directory.parent / "intake.json")
    alias = dict(read_json(Path("experiments/evaluations/teacher-breadth-first-2h-20261202.json"))
                 ["input_filename_aliases"])
    hits, scanned, errors = {}, {}, {}
    for source in sorted(Path("input/DirtyInputData").rglob("*")):
        if source.is_file() and not source.is_symlink() and not source.name.startswith("."):
            relative = source.relative_to("input").as_posix()
            name = alias.get(repr(relative), relative)
            if name not in intake["files"]:
                raise ValueError("Unprofiled source export")
            try:
                counts, size = scan_file(source)
            except (BadZipFile, OSError, EOFError, NotImplementedError) as failure:
                errors[name] = type(failure).__name__
                continue
            if size:
                scanned[name] = size
            if counts:
                hits[name] = counts
    totals = sum((Counter(result) for result in hits.values()), Counter())
    write_json(directory / "results.json", {"files_scanned": len(scanned), "bytes_read": sum(scanned.values()),
        "source_limit": LIMIT, "totals": totals, "files_with_matches": hits, "errors": errors,
        "intake_sha256": digest(directory.parent / "intake.json"), "seconds": perf_counter() - started,
        "scope": "Bounded raw phrase screening of readable text and ZIP members. Occurrences are not verified roles or product counts."})


if __name__ == "__main__":
    main()
