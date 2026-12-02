"""Restore and verify the official reference snapshots pinned for this task."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main():
    references = Path(__file__).resolve().parents[1] / "references"
    sources = json.loads((references / "sources.json").read_text(encoding="utf-8"))
    for source in sources:
        path = references / source["path"]
        expected = source["sha256"]
        if path.is_file() and sha256(path.read_bytes()) == expected:
            print(f"Verified {source['path']}")
            continue
        with urlopen(source["url"], timeout=60) as response:
            content = response.read()
        if sha256(content) != expected:
            raise SystemExit(f"Checksum mismatch for {source['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(path)
        print(f"Downloaded {source['path']}")


if __name__ == "__main__":
    main()
