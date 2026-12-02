"""Protect frozen supplier families and reduce padding within local training windows."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, numeric_prompt

task = Path.cwd()
base = task / "assets/sessions/teacher-five-hour-20261202"
run = base / "12-native-weighted-training"
mix = base / "11-native-weighted-curriculum"
manifest = read_json(mix / "manifest.json")
source = mix / "training.json"
if digest(source) != manifest["sha256"]:
    raise ValueError("Mixed training data changed")
original = read_json(base / "07-large-training/fit-config.json")
prior = read_json(task / "experiments/configs/teacher-breadth-first-2h-20261202-locked-confirmation-selection.json")
guard_files = {ROOT / prior["panels"][name]["path"] for name in ("original_supplier", "natural", "physical")}
protected = {row["expected"].rsplit("/", 1)[0] for f in guard_files for row in read_json(f) if row["expected"]}
catalog = Catalog(ROOT / original["catalog"])
global_guard = read_json(task / "datasets/checkdata/million-training-exclusions-v1.manifest.json")
protected.update(global_guard["family_ids"])
protected.update(read_json(base / "07-large-training/prepare-config.json")["held_out_families"])
excluded_leaves = set(global_guard["blocked_leaves"])
reserves = [path for path in sorted(catalog.leaves)
            if path not in excluded_leaves and path.rsplit("/", 1)[0] not in protected]
valid = set(reserves)
rng = Random(20261202512)
ordered = []
for row in read_json(source):
    if row["source_leaf"] not in valid:
        continue
    paths = [path for path in row["paths"] if path in valid]
    target = paths.index(row["source_leaf"]) + 1 if row["target"] else 0
    present = set(paths) | {row["source_leaf"]}
    while len(paths) < 200:
        path = rng.choice(reserves)
        if path not in present:
            present.add(path)
            paths.append(path)
    ordered.append({**row, "paths": paths, "target": target})
token_file = ROOT / original["models"][0]["download_path"] / "tokenizer.json"
tokenizer = Tokenizer.from_file(str(token_file))
batched = []
for lo in range(0, len(ordered), 48):
    window = ordered[lo:lo + 48]
    texts = ["\n".join(message["content"] for message in numeric_prompt(
        catalog, row["evidence"], row["language"], row["paths"])) for row in window]
    lengths = [len(item.ids) for item in tokenizer.encode_batch(texts, add_special_tokens=False)]
    batched.extend(row for _, row in sorted(zip(lengths, window, strict=True), key=lambda item: item[0]))
training = run / "training.json"
write_json(training, batched)
rel = lambda p: p.relative_to(ROOT).as_posix()
cfg = {key: original[key] for key in ("mode", "width", "models", "catalog", "reference")}
now = datetime.now(timezone.utc)
cfg.update(id="teacher-five-hour-20261202-12-native-weighted-training", seed=20261202512, batch_size=4,
           epochs=1, max_steps=270, checkpoint_steps=[32, 80, 144, 216],
           stop_at=(now + timedelta(seconds=740)).isoformat(), learning_rate=0.000002,
           output=rel(run / "results.json"), training=rel(training),
           hypothesis="Up-weight actual supplier wording and preserve realistic competitor ranks while adapting less aggressively.")
cfg["inputs"] = {rel(p): digest(p) for p in [source, training, mix / "manifest.json", *sorted(guard_files),
                                           token_file, ROOT / original["catalog"], task / "tools/teacher_wide_numeric.py"]}
write_json(run / "fit-config.json", cfg)
write_json(run / "training-manifest.json", {"records": len(batched), "protected_families": len(protected),
           "supplier_rows": sum(row["origin"] == "supplier" for row in batched),
           "sha256": digest(training), "length_bucket_window": 48, "planned_fit_seconds": 740})
