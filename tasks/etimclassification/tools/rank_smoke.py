"""Verify the installed candidate through the local WebTest HTTP contract."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic
from urllib.request import Request, urlopen

from runtime.sources import load_catalogs
from tools.evaluate_runtime import result_is_valid
from tools.gpu_capacity import wait_for_gpu
from tools.launch_candidate import task_path, verify_bundle
from tools.retrieval_session import read_json


def verify_output(address, payload, content_type, product_id, release, catalogs, expected_class=None,
                  expected_features=None, timeout=120):
    started = monotonic()
    request = Request(f"{address}/api/classify", payload, {"Content-Type": content_type})
    with urlopen(request, timeout=timeout) as stream:
        events = [json.loads(line) for line in stream]
    errors = [event["error"] for event in events if "error" in event]
    outputs = [event["result"] for event in events if "result" in event]
    if errors or len(outputs) != 1:
        raise ValueError(f"WebTest returned an invalid event stream: {errors}")
    result, = outputs
    if result["product_id"] != product_id or result["etim_version"] != release:
        raise ValueError("WebTest changed the product or release identity")
    if result["status"] == "error" or not result_is_valid(result, catalogs[release]):
        raise ValueError("WebTest returned a catalog-invalid result")
    if expected_class is not None and result["class_id"] != expected_class:
        raise ValueError("WebTest changed the known fixture class")
    filled = {feature["feature_id"]: feature["value"] for feature in result["features"]}
    if expected_features and any(filled.get(code) != value for code, value in expected_features.items()):
        raise ValueError("WebTest changed a verified fixture feature value")
    if not any(event.get("done") == 1 for event in events):
        raise ValueError("WebTest omitted stream completion")
    print(release, product_id, result["status"], result["class_id"],
          f"{monotonic() - started:.3f}s", flush=True)


def isolated_runtime(root, pointer_path, pointer, manifest):
    relative_paths = [pointer_path, pointer["installed_path"],
                      pointer.get("index_directory", ".artifacts/webtest-index"),
                      manifest["models"][0]["download_path"], "tools/launch_candidate.py",
                      "deliverables/WebTest", "deliverables/Cliscript"]
    policy = read_json(task_path(pointer["installed_path"]) / "resources/inference-policy.json")
    if not policy.get("packaged_runtime"):
        relative_paths.append("deliverables/agenttrained/runtime")
    relative_paths.extend(f".artifacts/{name}" for name in ("etim-stack", "etim-compatible", "etim-deps"))
    for relative in dict.fromkeys(relative_paths):
        source = task_path(relative)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, copy_function=link_or_copy, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            link_or_copy(source, target)


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def smoke_upload(address, fixture, catalogs, timeout=120):
    path = Path(fixture["path"])
    boundary = "ETIMTeacherFixture"
    release = fixture["release"]
    metadata = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="release"\r\n\r\n{release}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="example{path.suffix}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("ascii")
    payload = metadata + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
    verify_output(address, payload, f"multipart/form-data; boundary={boundary}",
                  fixture["product_id"], release, catalogs, fixture.get("class_id"),
                  fixture.get("features"), timeout)


def smoke(settings):
    pointer = read_json(task_path(settings["candidate"]))
    bundle = task_path(pointer["installed_path"])
    manifest = verify_bundle(bundle, pointer)
    catalogs = load_catalogs((bundle / "resources/catalogs").glob("*/*.zip"))
    command = ["deliverables/WebTest/start.command", "--candidate", settings["candidate"],
               "--device", settings["device"], "--port", "0"]
    with ExitStack() as stack:
        errors = stack.enter_context(TemporaryFile("w+"))
        root = task_path(".")
        environment = {**os.environ, "ETIM_PYTHON": sys.executable}
        if settings.get("isolated"):
            root = Path(stack.enter_context(TemporaryDirectory(prefix="etim-release-smoke-")))
            isolated_runtime(root, settings["candidate"], pointer, manifest)
            environment["PYTHONPATH"] = os.pathsep.join(
                str(root / ".artifacts" / name) for name in ("etim-stack", "etim-compatible", "etim-deps")
            )
            environment["HF_MODULES_CACHE"] = str(root / ".artifacts/smoke-hf-cache")
            environment["HF_HUB_OFFLINE"] = "1"
            print("Testing an isolated task directory outside the repository", flush=True)
        server = subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            first = server.stdout.readline()
            started = re.search(r"http://127\.0\.0\.1:\d+", first)
            if not started:
                errors.seek(0)
                raise RuntimeError(f"WebTest did not start: {errors.read()}")
            address = started.group()
            with urlopen(f"{address}/api/config", timeout=10) as stream:
                info = json.load(stream)
            if info["candidate"] != pointer["release_id"] or set(info["releases"]) != set(catalogs):
                raise ValueError("WebTest configuration differs from the verified candidate")
            products = settings["products"]
            for item in products:
                verify_output(address, json.dumps(item).encode("utf-8"), "application/json",
                              item["product_id"], item["release"], catalogs, item.get("expected_class"))
            rows = len(products)
            uploads = settings.get("uploads", [])
            if fixture := settings.get("fixture"):
                uploads = [fixture, *uploads]
            for fixture in uploads:
                smoke_upload(address, fixture, catalogs, settings.get("upload_timeout_seconds", 120))
                rows += 1
            print(f"{pointer['release_id']} · {settings['device']} · {rows} catalog-valid WebTest results", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def cli(settings):
    pointer = read_json(task_path(settings["candidate"]))
    bundle = task_path(pointer["installed_path"])
    manifest = verify_bundle(bundle, pointer)
    catalogs = load_catalogs((bundle / "resources/catalogs").glob("*/*.zip"))
    source = settings["fixture"]
    release = source["release"]
    environment = {**os.environ, "ETIM_CANDIDATE": settings["candidate"], "ETIM_PYTHON": sys.executable}
    path = task_path(".") / source["path"]
    command = ["deliverables/Cliscript/classify-etim", str(path), "--etim-version", release, "--limit", "1"]
    with ExitStack() as stack:
        root = task_path(".")
        if settings.get("isolated"):
            root = Path(stack.enter_context(TemporaryDirectory(prefix="etim-cli-smoke-")))
            isolated_runtime(root, settings["candidate"], pointer, manifest)
            environment.pop("PYTHONPATH", None)
        try:
            output = subprocess.run(command, cwd=root, env=environment, check=True, capture_output=True,
                                    text=True, timeout=120)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(error.stderr.strip()) from error
    results = [json.loads(line) for line in output.stdout.splitlines()]
    result, = results
    if result["product_id"] != source["product_id"] or result["class_id"] != source["class_id"]:
        raise ValueError("The shipped CLI changed the known fixture result")
    if not result_is_valid(result, catalogs[release]):
        raise ValueError("The shipped CLI lost the typed ETIM contract")
    filled = {feature["feature_id"]: feature["value"] for feature in result["features"]}
    if any(filled.get(code) != value for code, value in source.get("features", {}).items()):
        raise ValueError("The shipped CLI changed a verified fixture feature value")
    print(pointer["release_id"], "CLI", release, result["product_id"], result["class_id"],
          len(result["features"]), "typed feature values", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    settings = read_json(parser.parse_args().config)
    if headroom := settings.get("gpu_headroom_mib"):
        wait_for_gpu(headroom, settings["gpu_wait_seconds"])
    if settings.get("entrypoint") == "cli":
        cli(settings)
    else:
        smoke(settings)


if __name__ == "__main__":
    main()
