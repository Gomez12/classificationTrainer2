"""Local browser test for the installed ETIM candidate."""

import argparse
from contextlib import closing
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import traceback
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path[:0] = [str(TASK), str(TASK / "deliverables/agenttrained")]
from tools.launch_candidate import task_path, verify_bundle

MAX_UPLOAD = 64 * 1024 * 1024
MAX_PRODUCTS = 100
FORMATS = {".xml", ".txt", ".csv", ".zip", ".xlsx", ".xls", ".001", ".pdf"}
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/example.xml": ("example.xml", "application/xml")}


class Engine:
    def __init__(self, device, candidate="deliverables/candidate.json"):
        self.pointer = json.loads(task_path(candidate).read_text())
        self.bundle = task_path(self.pointer["installed_path"])
        self.manifest = verify_bundle(self.bundle, self.pointer)
        self.catalog_paths = sorted((self.bundle / "resources/catalogs").glob("*/*.zip"))
        self.releases = sorted({path.parent.name for path in self.catalog_paths}, key=float)
        self.policy = json.loads((self.bundle / "resources/inference-policy.json").read_text())
        self.device = device
        self.lock = Lock()
        self.model = self.catalogs = self.search = None
        self.class_catalogs = {}
        self.class_roles = None
        self.native_pdf_roles = None
        self.search_release = None

    def load_model(self, cuda_capacity=None):
        from runtime.class_names import localized_catalogs, read_class_names
        from runtime.class_roles import load_class_roles, load_native_roles
        from runtime.model import ChoiceModel, verify_model_files
        from runtime.sources import load_catalogs
        if self.model is None:
            ref = self.manifest["models"][0]
            path = task_path(ref["download_path"])
            verify_model_files(path, ref["files"])
            catalogs = load_catalogs(self.catalog_paths)
            model = ChoiceModel(path, self.bundle / "model/adapter", device=self.device, cuda_capacity=cuda_capacity)
            model.load_feature_adapter(self.bundle / "model/feature_adapter")
            if "feature_witness" in self.policy:
                model.load_inference_adapter(self.bundle / "model/feature_witness", "feature_witness")
            model.load_inference_adapter(self.bundle / "model/retrieval_adapter", "retrieval")
            model.feature_batch_size = 4
            if "rerank_prefix" in self.policy:
                model.load_inference_adapter(self.bundle / "model/reranker", "reranker")
                model.class_rank_batch_size = 2 if self.device != "cuda" else 8
            if "class_verifier" in self.policy:
                model.load_inference_adapter(self.bundle / "model/verifier", "verifier")
                self.policy["class_verifier"]["batch_size"] = 6 if self.device == "cuda" else 4
            if name := self.policy.get("epbd_verifier"):
                model.load_inference_adapter(self.bundle / "model/epbd_verifier", name)
            if self.policy.get("epbd_hrv"):
                model.load_inference_adapter(self.bundle / "model/hrv_verifier", "hrv_verifier")
            names = self.bundle / "resources/german-class-names.tsv"
            if names.is_file():
                self.class_catalogs = localized_catalogs(catalogs, read_class_names(names))
            roles = self.bundle / "resources/class-roles.tsv"
            if roles.is_file():
                self.class_roles = load_class_roles(roles, catalogs)
            native_roles = self.bundle / "resources/native-pdf-roles.tsv"
            if native_roles.is_file():
                self.native_pdf_roles = load_native_roles(native_roles, catalogs)
            self.catalogs, self.model = catalogs, model

    def prepare(self, release):
        from safetensors import safe_open
        from runtime.dense import HybridSearch
        self.load_model()
        if release != self.search_release:
            self.search = None
            self.search_release = None
            index = self.index_path(release)
            with safe_open(index, framework="pt", device="cpu") as stored:
                if stored.metadata() != self.index_metadata(release):
                    raise ValueError(f"Search index does not match the installed ETIM {release} candidate.")
                vectors = stored.get_tensor("vectors")
            self.search = HybridSearch({release: self.catalogs[release]}, self.model,
                                       adapter="retrieval", stored_vectors={release: vectors},
                                       class_limit=self.policy.get("class_limit", 64))
            self.search_release = release

    def index_path(self, release):
        index_root = task_path(self.pointer.get("index_directory", ".artifacts/webtest-index"))
        return index_root / f"{release}.safetensors"

    def index_metadata(self, release):
        return {"candidate_manifest": self.pointer["manifest_sha256"], "etim_release": release,
                "index_format": "1"}

    def build_indexes(self):
        from safetensors.torch import save_file
        from runtime.dense import DenseSearch
        self.load_model()
        search = DenseSearch(self.model, self.catalogs, adapter="retrieval")
        for release, (vectors, _) in search.vectors.items():
            target = self.index_path(release)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".part")
            save_file({"vectors": vectors.cpu().contiguous()}, temporary, metadata=self.index_metadata(release))
            temporary.replace(target)
            print(f"ETIM {release} search index saved", flush=True)

    def result(self, row, release):
        from runtime.infer import infer_row
        return infer_row(row, release, self.catalogs, self.search, self.model,
                         self.policy["class_margin"], self.policy["feature_margin"], self.policy["search"],
                         self.policy["class_unknown_bias"], self.policy["class_rank_prior"],
                         use_feature_adapter=True, class_catalog=self.class_catalogs.get(release),
                         rerank_prefix=self.policy.get("rerank_prefix"),
                         rerank_prior=self.policy.get("rerank_prior", .35),
                         expanded_numeric=self.policy.get("expanded_numeric", False),
                         rerank_locale=self.policy.get("rerank_locale"), class_roles=self.class_roles,
                         class_verifier=self.policy.get("class_verifier"),
                         feature_evidence=self.policy.get("feature_evidence"),
                         feature_witness=self.policy.get("feature_witness"), native_pdf_roles=self.native_pdf_roles,
                         epbd_fields=self.policy.get("epbd_fields", False),
                         epbd_verifier=self.policy.get("epbd_verifier"), epbd_hrv=self.policy.get("epbd_hrv"))


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, mime, content):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, value):
        self.respond(status, "application/json", json.dumps(value).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in STATIC:
            name, mime = STATIC[path]
            self.respond(200, mime, (HERE / name).read_bytes())
        elif path == "/api/config":
            engine = self.server.engine
            self.send_json(200, {"releases": engine.releases, "device": engine.device,
                                 "candidate": engine.pointer["release_id"]})
        else:
            self.send_error(404)

    def read_input(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_UPLOAD + 8192:
            raise ValueError("Send a product or a file of up to 64 MB.")
        mime = self.headers.get("Content-Type", "")
        body = self.rfile.read(size)
        if mime.partition(";")[0].strip() == "application/json":
            data = json.loads(body)
            fields = tuple(data.get(key) for key in ("product_id", "description", "release"))
            if not all(isinstance(value, str) and value.strip() for value in fields):
                raise ValueError("Enter a product ID, description and ETIM release.")
            locale = data.get("locale", "")
            if locale not in {"", "de", "en", "fr", "nl"}:
                raise ValueError("Select a supported product language.")
            ident, description, release = fields
            return release, {"source": "Manual entry", "ordinal": 1, "product_id": ident.strip(),
                             "evidence": {locale: description}}, None
        if not mime.startswith("multipart/form-data;"):
            raise ValueError("Choose a supported product file.")
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {mime}\r\n\r\n".encode() + body)
        if not message.is_multipart():
            raise ValueError("The upload is incomplete.")
        parts = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
        if not {"file", "release"} <= parts.keys():
            raise ValueError("Choose a file and ETIM release.")
        upload = parts["file"]
        name = Path((upload.get_filename() or "").replace("\\", "/")).name
        payload = upload.get_payload(decode=True)
        if Path(name).suffix.lower() not in FORMATS or not payload or len(payload) > MAX_UPLOAD:
            raise ValueError("Choose a supported file of up to 64 MB.")
        return parts["release"].get_payload(decode=True).decode().strip(), name, payload

    def do_POST(self):
        expected = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") not in {expected, f"localhost:{self.server.server_port}"} or (
            self.headers.get("Origin") and self.headers["Origin"] != f"http://{self.headers['Host']}"
        ):
            self.send_json(403, {"error": "Open the local WebTest address printed in the terminal."})
            return
        if self.path != "/api/classify":
            self.send_error(404)
            return
        engine = self.server.engine
        try:
            release, product, payload = self.read_input()
            if release not in engine.releases:
                raise ValueError("Choose a supported ETIM release.")
        except (ValueError, TypeError, AttributeError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if not engine.lock.acquire(blocking=False):
            self.send_json(409, {"error": "Another classification is running. Try again when it finishes."})
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.event(status="Loading model and ETIM search index…")
            engine.prepare(release)
            self.event(status="Classifying products…")
            count = 0
            if payload is None:
                self.event(result=engine.result(product, release))
                count = 1
            else:
                from runtime.infer import source_records
                with TemporaryDirectory(prefix="etim-webtest-") as directory:
                    path = Path(directory) / product
                    path.write_bytes(payload)
                    with closing(source_records(path)) as records:
                        for count, row in enumerate(islice(records, MAX_PRODUCTS + 1), 1):
                            if count > MAX_PRODUCTS:
                                break
                            self.event(result=engine.result(row, release))
            if not count:
                self.event(error="No products found in the source.")
            else:
                self.event(done=min(count, MAX_PRODUCTS), truncated=count > MAX_PRODUCTS)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                self.event(error=str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            engine.lock.release()

    def event(self, **value):
        self.wfile.write((json.dumps(value, ensure_ascii=True) + "\n").encode())
        self.wfile.flush()


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3940)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--build-search-index", action="store_true")
    parser.add_argument("--candidate", default="deliverables/candidate.json",
                        help="Task-relative path to a sealed candidate pointer")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Use native arm64 Python and a compatible PyTorch build, or select --device cpu.")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(4)
    engine = Engine(device, args.candidate)
    if engine.policy.get("packaged_runtime"):
        sys.path.insert(0, str(engine.bundle))
    if args.build_search_index:
        engine.build_indexes()
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"ETIM WebTest · http://127.0.0.1:{server.server_port} · {device.upper()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
