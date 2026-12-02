"""Serve the local GS1 test interface and stream results from the task CLI."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Timer
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as XML

WEB = Path(__file__).resolve().parent
TASK = WEB.parents[1]
sys.path.insert(0, str(TASK / "tools"))
from catalog import load_catalog

CLI = TASK / "deliverables/Cliscript/classify-gs1"
TEMP = TASK / "assets/webtest"
MAX_UPLOAD = 10 * 1024 * 1024
MARKETS = {"056", "442", "528"}
FORMATS = {".xml", ".txt", ".tsv", ".csv", ".xlsx", ".zip"}
LOCK = Lock()
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/example.xml": ("example.xml", "application/xml"),
}


def manual_xml(body):
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("Expected a product object.")
    ident, description, locale = (data.get(key) for key in ("id", "description", "locale"))
    if not all(isinstance(value, str) and value.strip() for value in (ident, description)):
        raise ValueError("Enter a product ID and description.")
    if len(ident) > 128 or len(description) > 8000 or locale not in ("nl", "en", "fr", ""):
        raise ValueError("Invalid product ID, description length or language.")
    root = XML.Element("Webshop", language=locale)
    group = XML.SubElement(root, "ArticleGroup", id="manual")
    item = XML.SubElement(XML.SubElement(group, "Articles"), "Article")
    XML.SubElement(item, "ArticleNumber").text = ident.strip()
    XML.SubElement(item, "Description").text = description.strip()
    return XML.tostring(root, encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def trusted(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and (
            origin is None or origin == f"http://{host}"
        )

    def headers_for(self, status, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()

    def reply(self, status, message):
        self.headers_for(status, "application/json")
        self.wfile.write(json.dumps({"error": message}).encode())

    def do_GET(self):
        if not self.trusted():
            return self.reply(403, "Use the local WebTest address.")
        path = urlsplit(self.path).path
        if path == "/api/status":
            info = self.server.candidate
            self.headers_for(200, "application/json")
            self.wfile.write(json.dumps(info).encode())
        elif path in STATIC:
            file, mime = STATIC[path]
            self.headers_for(200, mime)
            self.wfile.write((WEB / file).read_bytes())
        else:
            self.reply(404, "Page not found.")

    def do_POST(self):
        if not self.trusted() or self.headers.get("X-GS1-WebTest") != "1":
            return self.reply(403, "Use the local WebTest form.")
        url = urlsplit(self.path)
        if url.path not in {"/api/product", "/api/upload"}:
            return self.reply(404, "Endpoint not found.")
        if not self.server.candidate["ready"]:
            return self.reply(503, "Install the task assets before classifying.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, "Invalid request length.")
        if not 0 < size <= MAX_UPLOAD:
            return self.reply(413, "Supply a file or product up to 10 MB.")
        options = parse_qs(url.query)
        market = options.get("market", [""])[0]
        if market and market not in MARKETS:
            return self.reply(400, "Select a supported Benelux target market.")
        name = options.get("name", [""])[0].replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(name).suffix.lower()
        if url.path == "/api/upload" and suffix not in FORMATS:
            return self.reply(400, "Choose XML, TXT, TSV, CSV, XLSX or ZIP.")
        if not LOCK.acquire(blocking=False):
            return self.reply(409, "A classification is already running.")
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                return self.reply(400, "Incomplete request.")
            if url.path == "/api/product":
                body, name = manual_xml(body), "manual.xml"
            with TemporaryDirectory(dir=TEMP) as folder:
                path = Path(folder) / name
                path.write_bytes(body)
                flags = ["--limit", "100", "--device", self.server.device]
                if options.get("draft") == ["1"]:
                    flags.append("--draft-enrichment")
                if market:
                    flags += ["--requirements-profile", "benelux-diy-3.1.37.2", "--target-market", market]
                self.stream(path, flags)
        except (ValueError, TimeoutError) as error:
            self.reply(400, str(error))
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            LOCK.release()

    def stream(self, path, flags):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            process = subprocess.Popen([str(CLI), str(path), *flags], cwd=TASK,
                                       stdout=subprocess.PIPE, env=env)
        except OSError:
            return self.reply(503, "The GS1 CLI could not start.")
        with process:
            timer = Timer(600, process.kill)
            timer.start()
            try:
                self.headers_for(200, "application/x-ndjson")
                for line in process.stdout:
                    row = json.loads(line)
                    brick = self.server.catalog.get(row.get("brick_code"))
                    if brick:
                        row["brick_title"] = brick["title"]
                        row["brick_hierarchy"] = brick["path"]
                    self.wfile.write(json.dumps(row).encode() + b"\n")
                    self.wfile.flush()
                if process.wait() != 0:
                    self.wfile.write(b'{"type":"run_error","reason":"Classification ended with an error. See the server terminal."}\n')
            except (ValueError, AttributeError):
                self.wfile.write(b'{"type":"run_error","reason":"The classifier returned an invalid result."}\n')
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3942)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    manifest = json.loads((TASK / "deliverables/agenttrained/manifest.json").read_text())
    TEMP.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.device = args.device
        server.candidate = {key: manifest[key] for key in ("version", "model", "gpc_release")}
        server.candidate["ready"] = CLI.is_file() and all(
            (TASK / path).is_file() for path in manifest["artifact_sha256"]
        )
        server.catalog = load_catalog() if server.candidate["ready"] else {}
        print(f"GS1 WebTest at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
