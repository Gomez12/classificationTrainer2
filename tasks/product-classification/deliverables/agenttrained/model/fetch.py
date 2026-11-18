"""Download and verify the exact checkpoint declared by this bundle."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("reference.json").read_bytes())
    options.destination.mkdir(parents=True, exist_ok=True)
    for filename, checksum in reference["files"].items():
        target = options.destination / filename
        if target.exists() and sha(target) == checksum:
            continue
        staged = target.with_suffix(target.suffix + ".part")
        url = f"{reference['source']}/resolve/{reference['revision']}/{filename}"
        try:
            with urlopen(url, timeout=120) as response, staged.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if sha(staged) != checksum:
                raise ValueError(f"Downloaded checksum mismatch: {filename}")
            staged.replace(target)
            print(f"Verified {filename}", flush=True)
        finally:
            staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
