# EZ-base AgentTrained

Version `v0.1.0-rc.1` is a local release candidate for trial use. It combines a four-language EZ-base catalog with a deterministic shortlist and constrained LiquidAI LFM3-1.7B choice scoring. The pinned model is the unmodified post-trained checkpoint. Real-product accuracy has yet to be measured.

## Install and run

From this bundle directory, with Python 3.11 and roughly 4 GB of model storage available:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python model/fetch.py ./local-model
.venv/bin/python classify.py --model-dir ./local-model --input examples/synthetic-products.json
```

`AGENTTRAINED_MODEL_DIR` provides the model path when `--model-dir` is omitted. All checkpoint files are checked against `model/reference.json` before use. The exact upstream revision supplies the tokenizer, configuration, code, chat template and weights. Once provisioned, the bundle runs locally. A bundle extracted from its release tag needs only its own files, the downloaded checkpoint and Python dependencies.

The default device is CUDA, Apple Metal or CPU depending on availability. The bootstrap was exercised with PyTorch 2.15 and Transformers 5.23 on macOS arm64. CPU inference uses float32 and can require more RAM and time. On Metal, set `PYTORCH_ENABLE_MPS_FALLBACK=1` if a required operator is missing. Start a file request with `--input PATH`, or send UTF-8 JSON to stdin with `--input - --format json`.

```sh
printf '%s\n' '{"sku":"DEMO","description":"Metal-frame safety glasses for workshop eye protection"}' |
  .venv/bin/python classify.py --model-dir ./local-model --format json --description-language en-GB
.venv/bin/python -m unittest discover -s tests -v
```

## Data contracts

Supported inputs are JSON, JSON Lines, CSV, TSV, XLSX, XML, UTF-8 text with identifiable field labels, and ZIP files containing supported files. For ambiguous extensions use `--format`. A common table layout has one header row and one article per row. Identifiers are read as strings where the source preserves them. Store identifiers as text in spreadsheets to preserve leading zeroes. Use a recognized alias such as `Artikelnummer`, `ArticleId`, `SKU`, `PartNumber` or `ProductId`. Unidentified records still produce an `invalid_input` result with a source and a reason. Input files and archive members have size limits.

Stdout contains a JSON array. Each element conforms to the bundled [product result schema](schemas/product-result.schema.json). The object includes its release ID and the record locator. Review cases carry a structured reason and a null classification payload. Inference failures carry an `error` result. Confidence is null because probability calibration is unavailable. Version 1 emits EZ-base entries. Adding a classification system requires a new compatible schema branch or a new schema version.

`InputLanguage` is a source-provided tag when valid or a conservative heuristic estimate, using `und` for short or inconclusive evidence. Description routing uses an exact catalog language, then a matching primary language, then Dutch. The result exposes both the requested and the actual tag. Official catalog descriptions are used as supplied. The snapshot is versioned independently from the model. The runtime builds its search index from the bundled snapshot at startup.

Set the bundle path explicitly in a host integration to pin a candidate or a separately installed stable release. Commands write diagnostics to stderr and return each product's outcome on stdout. The model licenses apply separately from the catalog source terms. [LiquidAI LFM3 license](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/LICENSE)
