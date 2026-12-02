"""Reuse prior intake profiles only for byte-identical files."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from framework.methodology.state import digest, read_json, write_json
from hill_downloaded_input_profile import profile_file
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

root = Path("input")
output = Path("assets/sessions/teacher-five-hour-20261202")
prior = read_json(Path("experiments/evaluations/teacher-breadth-first-2h-20261202.json"))
aliases = dict(prior["input_filename_aliases"])
old = {**prior["additional_input_profiles"], **{
    "DirtyInputData/" + name: row for name, row in prior["source_profile"].items()
}}
files, evidence, changes = {}, {}, {}
stop = monotonic() + 600
for path in sorted((root / "DirtyInputData").rglob("*")):
    if not path.is_file() or path.is_symlink() or path.name.startswith("."):
        continue
    relative = path.relative_to(root).as_posix()
    name = aliases.get(repr(relative), relative)
    checksum = digest(path)
    if old.get(name, {}).get("sha256") == checksum:
        files[name] = old[name]
        continue
    def parse(source, meta):
        if source.parent == root / "DirtyInputData":
            yield from records_for(source, meta)
        else:
            yield from records_for(source, meta)
    relative_safe = name.encode("utf-8", "backslashreplace").decode("utf-8")
    changes[relative_safe] = "changed" if name in old else "added"
    row, sampled, _ = profile_file(path, relative_safe, checksum, parse, stop, 40)
    files[relative_safe] = row
    evidence[relative_safe] = list(sampled)
    print(relative_safe, row["articles"], row["groups"], row["failures"], flush=True)

write_json(output / "intake-private-sample.json", evidence)
write_json(output / "intake.json", {
    "files": files, "changes": changes, "removed": sorted(old.keys() - files.keys()),
    "articles_counted": sum(row.get("articles") or 0 for row in files.values()),
    "groups_summed_per_file": sum(row.get("groups") or 0 for row in files.values()),
    "formats": Counter(row["format"] for row in files.values()),
    "unresolved_counts": [name for name, row in files.items()
                          if row.get("articles") is None or row.get("complete") is False],
})
