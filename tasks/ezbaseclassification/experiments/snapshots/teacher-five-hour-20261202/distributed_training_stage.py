"""Schedule representative and shorter batches for the expanded training fit."""
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tokenizers import Tokenizer

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_breadth_dataset import balanced
from teacher_wide_numeric import Catalog, numeric_prompt

task = Path.cwd()
base = task / "assets/sessions/teacher-five-hour-20261202"
mix = base / "26-factual-distributed-training"
run = base / "27-distributed-field-fit"
source_file = mix / "training.json"
receipt = read_json(mix / "results.json")
if digest(source_file) != receipt["training_sha256"]:
    raise ValueError("Training dataset fingerprint changed")
incoming = read_json(source_file)
seed = 20261202527
buckets = {}
for origin in ("distributed_catalog_synthetic", "supplier", "synthetic"):
    by_family = {row["family"]: row for row in incoming if row["origin"] == origin}
    buckets[origin] = deque(by_family[key] for key in balanced(by_family, seed))
schedule = []
while len(schedule) < len(incoming):
    for bucket in buckets.values():
        if bucket:
            schedule.append(bucket.popleft())
assert len(schedule) == len({row["family"] for row in schedule})
old = read_json(base / "12-native-weighted-training/fit-config.json")
catalog = Catalog(ROOT / old["catalog"])
token_file = ROOT / old["models"][0]["download_path"] / "tokenizer.json"
tokenizer = Tokenizer.from_file(str(token_file))
prepared = []
for start in range(0, len(schedule), 48):
    window = schedule[start:start + 48]
    prompts = ["\n".join(message["content"] for message in numeric_prompt(
        catalog, row["evidence"], row["language"], row["paths"])) for row in window]
    sizes = [len(item.ids) for item in tokenizer.encode_batch(prompts, add_special_tokens=False)]
    prepared.extend(row for _, row in sorted(zip(sizes, window, strict=True), key=lambda pair: pair[0]))
training = run / "training.json"
write_json(training, prepared)
relative = lambda p: p.relative_to(ROOT).as_posix()
cfg = {key: old[key] for key in ("mode", "width", "models", "catalog", "reference")}
now = datetime.now(timezone.utc)
cfg.update(id="teacher-five-hour-20261202-27-distributed-field-fit", seed=seed, batch_size=4,
           epochs=1, max_steps=340, checkpoint_steps=[32,80,128,192,256,320],
           stop_at=(now + timedelta(seconds=1610)).isoformat(), learning_rate=0.000002,
           output=relative(run / "results.json"), training=relative(training),
           hypothesis="Expand independent group training and distribute true qualifiers across fields to improve structured product classification.")
cfg["inputs"] = {relative(p): digest(p) for p in [source_file, training, mix / "results.json", token_file,
                    ROOT / cfg["catalog"], task / "tools/teacher_wide_numeric.py"]}
write_json(run / "fit-config.json", cfg)
write_json(run / "training-manifest.json", {"records": len(prepared), "sha256": digest(training),
           "origins": Counter(row["origin"] for row in prepared), "length_window": 48,
           "prefix_320": Counter(row["origin"] for row in prepared[:320])})
