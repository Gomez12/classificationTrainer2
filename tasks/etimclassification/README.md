# ETIM Product Classification and Feature Extraction

This task will train a model to return an ETIM class and populated features per product ID for a requested ETIM release. See the [task definition](TASK_SPEC.md) for the result contract and evaluation criteria.

| Directory | What to put there |
| --- | --- |
| `input/DirtyInputData/` | Representative product exports with IDs and any available descriptions, specifications, and supplier classifications. Original files and archives are fine. |
| `input/GoldenInputData/` | Examples with verified ETIM classes or feature values. Include the ETIM release and product IDs used to match the source records. |
| `references/raw/<release>/` | Official ETIM catalog files, one directory per release. For example, use `references/raw/10.0/`. [ETIM International downloads](https://www.etim-international.com/downloads/) |

Copy the files as supplied. Where available, retain the supplier, language, export date, and annotation release. The input files and raw reference files are excluded from Git.

After copying the files, run `python -m framework prepare etimclassification` from the repository root to inspect the inventory. The first Teacher session will profile the data before selecting initial releases and ingestion adapters.

## Local inference

The [candidate launcher](deliverables/Cliscript/classify-etim) loads the installed bundle and checks its manifest. Run it with a product file and the explicitly requested release.

```sh
tasks/etimclassification/deliverables/Cliscript/classify-etim products.xml --etim-version 10.0 --limit 20
```

Omit `--limit` to stream all products. Standard output contains one JSON line per product in the [result contract](deliverables/agenttrained/schemas/result.schema.json). It includes the source locator, product ID, result status, class code, typed feature values, and unresolved features. The judge receives up to 64 candidate classes and up to 128 values per feature. Values remain bounded by the release catalog and the observed evidence.

The candidate uses LFM3-1.7B and local LoRA adapters on CUDA. Install the [runtime dependencies](deliverables/agenttrained/requirements.txt) when using a fresh environment. The [model reference](deliverables/agenttrained/model/reference.json) pins the base revision and checksums. The local release store under `.artifacts/releases/` contains the verified adapters, catalog archives, and inference policy.

Deterministic readers cover BMEcat XML, WebShopXML, delimited files, ZIP members, spreadsheets, current DATANORM article rows, and the recognized LTS PDF price-list layout. Other PDF layouts may require their own article boundary reader. See the [dashboard](deliverables/CurrentState/index.html) for measured coverage and quality.


## Task-local artifacts

Copy the entire task directory, including its hidden `.artifacts/` folder, for local inference. The folder contains the pinned base weights, installed releases, training checkpoints, evaluation files, and local Python dependency packages. Catalog source files live under `references/raw/` and supplied data under `input/`. Large artifacts and protected records are ignored by Git. A Git checkout requires the task-local artifact folder to be supplied separately.

The launcher uses the task directory to resolve assets, and accepts input paths relative to the caller's working directory. Inference requires a compatible Python environment with CUDA-enabled PyTorch and an NVIDIA driver. Teacher session orchestration uses the shared repository framework. Experiment artifact paths are relative to the task directory.

## Apple Silicon WebTest

The [WebTest](deliverables/WebTest/README.md) runs from a copy of this task directory with its bundled Mac dependency wheels and model assets. Use `./deliverables/WebTest/start.command` from the task directory and open the local address shown in the terminal.
