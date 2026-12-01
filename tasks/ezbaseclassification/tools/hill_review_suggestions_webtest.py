"""Verify the focused suggestions through the local WebTest upload handler."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_review_suggestions_intake import suggestions
from teacher import FOLDER, update_current


UPLOAD = """
const web = await import(process.env.EZBASE_REVIEW_WEBTEST);
const form = new FormData();
form.set("file", Bun.file(process.env.EZBASE_REVIEW_XML), "wd40.xml");
const response = await web.fetch(new Request("http://127.0.0.1:3939/api/classify", {method:"POST", body:form}));
if (!response.ok) throw new Error("WebTest HTTP " + response.status);
console.log(JSON.stringify(await response.json()));
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    environment = {**os.environ, "EZBASE_REVIEW_WEBTEST": str(ROOT / config["server"]),
                   "EZBASE_REVIEW_XML": str(ROOT / config["fixture"])}
    environment.pop("EZBASE_AGENT", None)
    raw = subprocess.check_output(["bun", "-e", UPLOAD], cwd=ROOT, env=environment, timeout=100)
    result, = json.loads(raw)
    expected = read_json(ROOT / config["live"]["path"])["records"][0]
    primary = result["Classification"][0]
    if (result["ProductId"] != expected["id"] or primary["Status"] != expected["status"]
            or primary["Reason"] != expected["reason"] or suggestions(result) != expected["current"]):
        raise ValueError("The WebTest result differs from the verified WD-40 preview")
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - started
    write_json(output, {"backend": "cpu", "seconds": seconds, "pairs": 1, "pairs_per_minute": 60 / seconds,
                        "suggestions": expected["current"], "response": result})
    update_current(phase="Verified the original WD-40 article through the WebTest upload handler",
                   device="cpu", hill_metrics={"paired cases": 1, "suggestions": len(expected["current"])},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
