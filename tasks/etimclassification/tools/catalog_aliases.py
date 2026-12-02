"""Generate optional German retrieval aliases from official English ETIM captions."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from time import monotonic

from runtime.decisions import compact, label
from runtime.model import ChoiceModel, verify_model_files


def clean_alias(answer, source):
    answer = answer.strip().strip('*"`')
    answer = re.sub(r"^(?:deutsch|titel|übersetzung|german|translation)\s*:\s*", "", answer, flags=re.I)
    answer = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", answer).strip(' *"`.:')
    if len(answer) > 110 or not re.search(r"[A-Za-zÄÖÜäöüß]", answer):
        return None
    if compact(answer) == compact(source) or re.search(r"https?://|<\||\bETIM\b", answer, re.I):
        return None
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_bytes())
    root = Path(".artifacts")
    catalogs = json.loads((root / "catalogs.json").read_bytes())
    reference = config["models"][0]
    verify_model_files(reference["download_path"], reference["files"])
    model = ChoiceModel(reference["download_path"])
    captions = sorted({label(entry, "en") for tables in catalogs.values() for entry in tables["Class"].values()})
    output = root / f'{config["id"]}.json'
    aliases = {}
    start = monotonic()
    batch_size = config.get("batch_size", 96)
    for offset in range(0, len(captions), batch_size):
        batch = captions[offset:offset + batch_size]
        prompts = [model.encode(
            "Translate the English technical product category into one concise German catalog noun phrase. "
            "Preserve the kind of product, including accessory, spare part or complete device. "
            "Return only the German name, with no explanation.\nEnglish: " + caption
        ) for caption in batch]
        for caption, answer in zip(batch, model.generate_answers(prompts, max_new_tokens=24), strict=True):
            alias = clean_alias(answer, caption)
            if alias:
                aliases[caption] = alias
        if offset % (batch_size * 10) == 0 or offset + batch_size >= len(captions):
            payload = {"model_revision": reference["revision"], "language": "de", "captions": len(captions),
                       "processed": offset + len(batch), "elapsed_seconds": monotonic() - start, "aliases": aliases}
            temporary = output.with_suffix(".part")
            temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
            temporary.replace(output)
            print("Processed", payload["processed"], "of", len(captions), "accepted", len(aliases), flush=True)
    with output.open("rb") as stream:
        print("SHA-256", file_digest(stream, "sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    main()
