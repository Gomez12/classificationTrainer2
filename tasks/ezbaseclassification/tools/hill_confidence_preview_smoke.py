"""Verify the confidence field through the CLI launcher and the existing Bun WebTest."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, SOURCE_TASK, TASK, update_current


BUN_PILOT = """
const web = await import(process.env.EZBASE_SMOKE_SERVER);
const exact = JSON.parse(process.env.EZBASE_SMOKE_EXACT);
const ambiguous = JSON.parse(process.env.EZBASE_SMOKE_AMBIGUOUS);
const destination = "http://127.0.0.1:3939/api/classify";
const payload = new FormData();
payload.set("productId", exact.ProductId);
payload.set("text", exact.Description);
const form = await web.fetch(new Request(destination, {method: "POST", body: payload}));
if (!form.ok) throw new Error("WebTest rejected the single-item form");
const one = await form.json();
const upload = new FormData();
upload.set("file", new Blob([JSON.stringify([exact, ambiguous, {Description: "Missing product identifier"}])]),
           "confidence-smoke.json");
const response = await web.fetch(new Request(destination, {method: "POST", body: upload}));
if (!response.ok) throw new Error("WebTest rejected the uploaded file");
const batch = await response.json();
const traditional = new FormData();
traditional.set("file", Bun.file(process.env.EZBASE_SMOKE_XML), "example.xml");
const xml = await web.fetch(new Request(destination, {method: "POST", body: traditional}));
if (!xml.ok) throw new Error("WebTest rejected its example XML");
console.log(JSON.stringify({single: one, batch, xml: await xml.json()}));
"""


def entry(result):
    return result["Classification"][0]


def verify(result, status=None, reason=None):
    choice = entry(result)
    if status is not None and choice["Status"] != status:
        raise ValueError(f"Unexpected preview status: {choice['Status']}")
    if reason is not None and choice["Reason"] != {"Code": reason}:
        raise ValueError(f"Unexpected preview reason: {choice['Reason']}")
    confidence = choice["Confidence"]
    if choice["Status"] == "classified":
        if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
            raise ValueError("The classified article lacks a finite probability")
    elif confidence is not None:
        raise ValueError("The preview gave a path probability without a selected path")
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    env = {
        **os.environ, "AGENTTRAINED_BUNDLE": str(TASK / "deliverables/Cliscript"),
        "AGENTTRAINED_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("EZBASE_AGENT", None)
    launcher = SOURCE_TASK / "deliverables/Cliscript/classify"
    info = json.loads(subprocess.check_output([launcher, "--preview-info"], env=env, timeout=45))
    if info.get("confidenceProfile") != config["profile_id"]:
        raise ValueError("The normal launch command did not load the selected profile")
    exact = config["exact"]["input"]
    ambiguous = config["ambiguous"]["input"]
    direct_raw = subprocess.check_output([launcher, "--input", "-", "--format", "json"], env=env, timeout=105,
                                        input=json.dumps([exact, ambiguous], ensure_ascii=False).encode())
    direct = json.loads(direct_raw)
    verify(direct[0], "classified")
    verify(direct[1], "needs_review", "ambiguous_product")
    tool = shutil.which("bun")
    if tool is None:
        raise FileNotFoundError("The WebTest smoke test requires Bun")
    env.update(EZBASE_SMOKE_EXACT=json.dumps(exact, ensure_ascii=False),
               EZBASE_SMOKE_AMBIGUOUS=json.dumps(ambiguous, ensure_ascii=False),
               EZBASE_SMOKE_SERVER=str(ROOT / config["server"]),
               EZBASE_SMOKE_XML=str(ROOT / config["example_xml"]))
    web = json.loads(subprocess.check_output([tool, "-e", BUN_PILOT], cwd=ROOT, env=env, timeout=180))
    for row in [*web["single"], *web["batch"], *web["xml"]]:
        verify(row)
    if len(web["single"]) != 1 or len(web["batch"]) != 3 or len(web["xml"]) != 2:
        raise ValueError("The shim altered the article count")
    for left, right in zip(direct, web["batch"][:2], strict=True):
        if left["ProductId"] != right["ProductId"] or entry(left) != entry(right):
            raise ValueError("The uploaded JSON differs from the direct CLI output")
    if entry(web["single"][0]) != entry(direct[0]):
        raise ValueError("The WebTest single article differs from the direct CLI decision or probability")
    verify(web["batch"][2], "invalid_input", "missing_product_id")
    expected = config["exact"]["expected"]
    detail = entry(direct[0])["EzBaseClassification"]
    path = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5))
    if path != expected:
        raise ValueError("The exact smoke fixture did not retain its known classification")
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": info["catalog"], "profile": info["confidenceProfile"], "direct": direct,
                        "web": web, "elapsed_seconds": monotonic() - started})
    update_current(phase="Verified CPU CLI, WebTest form and JSON/XML uploads end to end",
                   hill_metrics={"direct CLI records": len(direct), "WebTest records": sum(map(len, web.values()))},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
