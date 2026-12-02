"""Evaluate whether changing context disambiguates an identical source term."""

from collections import Counter
from contextlib import nullcontext
import csv
from pathlib import Path
import re
import sys
from time import perf_counter

from peft import PeftModel

from experiment import LANGUAGES, ROOT, SESSION, TASK, evaluate, normalize, torch, verified_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from framework.methodology.state import digest, read_json, write_json
from framework.training.governance import verify_models


def cases(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            source = row["source"]
            for target in LANGUAGES:
                if target == source:
                    continue
                yield {"group": row["group"], "context": row["context"], "sourcelanguage": source,
                       "targetlanguage": target, "text": row["text"], "reference": row[target].split("|")[0],
                       "accepted_terms": row[target].split("|")}


def audit(outputs):
    pairs = {}
    counts = Counter()
    for row in outputs:
        output = normalize(row["translation"]).strip("«»“”\"' .,")
        expected = {normalize(term) for term in row["accepted_terms"]}
        # Allow a determiner, while still requiring a standalone term in the target language.
        term = re.sub(r"^(?:de|het|een|le|la|un|une|the|a|an|der|die|das|ein|eine) ", "", output)
        row["accepted"] = output in expected or term in expected
        counts.update(requests=1, accepted=row["accepted"])
        key = (row["sourcelanguage"], row["targetlanguage"], row["text"])
        pairs.setdefault(key, []).append((expected, row["accepted"]))
    for (one, first), (two, second) in pairs.values():
        # Overlapping target labels give no evidence of a context effect.
        if one.isdisjoint(two):
            counts.update(disjoint_pairs=1, both_senses_correct=first and second)
    return dict(counts)


def main(candidate, transfer=False):
    start = perf_counter()
    config = TASK / "experiments/configs/lfm3-1.7b.json"
    reference = read_json(config)
    verify_models([reference])
    folder = ROOT / reference["download_path"]
    for file, checksum in reference["files"].items():
        if digest(folder / file) != checksum:
            raise ValueError(f"Model artifact changed: {file}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda"},
    ).eval()
    model = PeftModel.from_pretrained(model, verified_checkpoint(candidate), adapter_name=candidate).eval()
    panel_name = "context-transfer-v1.tsv" if transfer else "context-v1.tsv"
    panel = TASK / "datasets/checkdata/goldensynthetic" / panel_name
    rows = list(cases(panel))
    arms = {}
    stage = "context-transfer" if transfer else "context"
    if transfer:
        model.load_adapter(verified_checkpoint("expanded"), adapter_name="expanded")
        conditions = (("expanded", "expanded", True), (candidate, candidate, True),
                      (f"{candidate}-empty-context", candidate, False))
    else:
        conditions = (("baseline", None, True), (candidate, candidate, True),
                      (f"{candidate}-empty-context", candidate, False))
    for arm, adapter, context in conditions:
        requests = rows if context else [{**row, "context": ""} for row in rows]
        if adapter:
            model.set_adapter(adapter)
        with nullcontext() if adapter else model.disable_adapter():
            arms[arm] = evaluate(model, tokenizer, requests)
    results = {name: audit(outputs) for name, outputs in arms.items()}
    write_json(SESSION / f"{stage}-outputs.json", arms)
    write_json(SESSION / f"{stage}.json", {"model": reference["id"], "candidate": candidate, "results": results,
                                         "seconds": perf_counter() - start,
                                         "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                                         "inputs": {p.relative_to(ROOT).as_posix(): digest(p)
                                                    for p in (config, panel, Path(__file__))}})
    print(results, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["contrast", "--transfer"]:
        main("contrast", transfer=True)
        raise SystemExit
    if len(sys.argv) != 2 or sys.argv[1] not in {"adaptation", "expanded", "catalog"}:
        raise SystemExit("Specify adaptation, expanded or catalog")
    main(sys.argv[1])
