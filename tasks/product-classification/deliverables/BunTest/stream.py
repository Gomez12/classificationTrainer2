"""Emit the pinned AgentTrained file pipeline as one JSON object per line."""

import json
import mimetypes
from pathlib import Path
import sys


def main():
    bundle, source = map(Path, sys.argv[1:])
    # Openpyxl needs MIME defaults. Keep them independent of the host's configuration files.
    mimetypes.knownfiles.clear()
    sys.path.insert(0, str(bundle))
    from runtime.classifier import Classifier
    from runtime.supplier_input import iter_file_products

    classifier = Classifier(bundle, bundle.parent / "local-model", "auto")
    for product in iter_file_products(source, source.suffix.lower()):
        result, _ = classifier.classify(product, "nl-NL")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
