"""Generic host entry point for classifying a file or stdin."""

import argparse
import json
import os
from pathlib import Path
import sys

from .archives import MAX_FILE
from .classifier import Classifier
from .ingest import LANGUAGE_TAG, Product, safe_parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="-", help="Path or - for stdin")
    parser.add_argument("--format", help="Override file extension or identify the stdin format")
    parser.add_argument("--description-language", default="nl-NL")
    parser.add_argument("--model-dir", type=Path, default=os.getenv("AGENTTRAINED_MODEL_DIR"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    if not LANGUAGE_TAG.fullmatch(args.description_language):
        parser.error("--description-language must be a BCP 47 language tag")
    bundle = Path(__file__).resolve().parents[1]
    classifier = Classifier(bundle, args.model_dir, args.device)
    source = "<stdin>" if args.input == "-" else Path(args.input).name
    suffix = "." + args.format.lower().lstrip(".") if args.format else Path(source).suffix.lower()
    if args.input == "-":
        raw = sys.stdin.buffer.read(MAX_FILE + 1)
        products = safe_parse(raw, source, suffix)
    else:
        try:
            with Path(args.input).open("rb") as stream:
                raw = stream.read(MAX_FILE + 1)
        except OSError:
            products = [Product(source, "$", None, None, "", "und", "input_unreadable")]
        else:
            products = safe_parse(raw, source, suffix)
    sys.stdout.write("[")
    for index, product in enumerate(products):
        result, _ = classifier.classify(product, args.description_language)
        if index:
            sys.stdout.write(",")
        sys.stdout.write("\n" + json.dumps(result, ensure_ascii=False, allow_nan=False))
        sys.stdout.flush()
    sys.stdout.write("\n]\n")


if __name__ == "__main__":
    main()
