# ETIM WebTest on Apple Silicon

The WebTest runs the local ETIM candidate with the same catalog releases, adapters and inference policy as the command-line candidate. It follows the EZ-base WebTest workflow with manual entry, file upload, streamed results and JSON download.

## Start on a Mac M1

Use macOS 14 or newer on Apple Silicon. The task includes native arm64 builds of uv and Python 3.12. Copy the entire `etimclassification` directory, including its hidden `.artifacts/` directory. From inside the task directory, run:

```sh
./deliverables/WebTest/start.command
```

Open [http://127.0.0.1:3940](http://127.0.0.1:3940). The launcher binds to loopback. Stop it with Ctrl+C. Use `--port 3941` to select a different port, or `--device cpu` to run inference on the CPU. On a supported Mac, automatic device selection uses Metal via PyTorch MPS. [PyTorch MPS documentation](https://docs.pytorch.org/docs/main/notes/mps.html)

On first launch, uv uses the bundled Python 3.12 interpreter to create `.venv/WebTest-uv-py312/` and installs the pinned dependencies from the local Apple Silicon wheels. Setup and inference run offline. [uv 0.13.4](https://github.com/astral-sh/uv/releases/tag/0.13.4) · [Standalone Python 3.12.15](https://github.com/astral-sh/python-build-standalone/releases/tag/20261013)

Model files, adapters and catalogs are read locally. First classification loads the model and the supplied search index for the selected ETIM release. Subsequent requests for that release reuse both. The default candidate uses three adapters. The optional German ranking candidate adds one adapter. The adapters share one FP16 base model on Apple Silicon.

## Optional German ranking candidate

Start the sealed experimental profile from the same task directory.

```sh
./deliverables/WebTest/start.command --candidate deliverables/candidates/v0.1.0-rc.3.json
```

Choose **Deutsch** for German manual entries. For uploads, the source parser determines the product language. The experimental German route examines up to 256 classes and ranks them into a 64-option decision menu. Other languages take the standard class route. The feature specialist and its 128-option limit are shared. The standard launcher opens the default candidate.

## Optional trained retrieval candidate

Version `v0.1.0-rc.4` uses the same decision policy as `rc.3` with a fine-tuned retrieval adapter and five rebuilt ETIM indexes.

```sh
./deliverables/WebTest/start.command --candidate deliverables/candidates/v0.1.0-rc.4.json
```

The frozen comparison found modest gains on authored and provisional examples. Both candidates correctly classified 3 of 41 independently verified supplier products and matched 0 of their 98 audited feature values. See the [embedding session report](../CurrentState/etim-embedding-20261202.html).

## Optional candidate with trained retrieval and expanded catalog readers

Start `v0.1.0-rc.8` from the same task directory.

```sh
./deliverables/WebTest/start.command --candidate deliverables/candidates/v0.1.0-rc.8.json
```

This candidate supports ETIM 7.0 through 11.0, retrieves up to 256 classes and considers up to 128 values per feature. It includes a multilingual retrieval adapter and freshly rebuilt indexes for all five releases. The task directory includes the sealed runtime, model weights, trained adapters, catalogs and search indexes.

PDF readers cover the supported KNIPEX, SKF and REYHER tables and the metric hex bolt section of the Würth Canada catalog. The metric bolt class follows the requested ETIM release. EPBD workbook uploads preserve product identifiers and use French or Dutch category and specification fields from the workbook. See the [five-hour session report](../CurrentState/etim-five-20261202.html) for the evaluated product groups and results.

## Optional candidate for heat-recovery ventilation workbooks

Start `v0.1.0-rc.10` from the task directory with the same offline launcher.

```sh
./deliverables/WebTest/start.command --candidate deliverables/candidates/v0.1.0-rc.10.json
```

Upload an EPBD workbook and select an ETIM release from 7.0 through 11.0. For products explicitly declared as double-flow heat recovery units, this candidate combines a trained language verifier with a fitted model of the workbook's airflow, fan power and thermal efficiency. A complete, partial or explicitly absent summer bypass produces the corresponding typed ETIM value. When both fan motor declarations agree, ETIM 7 includes the Boolean direct-current motor field. The [session report](../CurrentState/etim-hrv-20261202.html) lists the confirmation results and remaining class errors.

## Try the candidate

Select an ETIM release and enter a product ID with descriptions and specifications, or upload a file of up to 64 MB. The WebTest streams up to 100 results per request. Each result shows the class and typed values or the reason it needs review. Expand the JSON view to inspect unresolved features and source locators.

Try [example.xml](example.xml) with release 10.0. It describes cable tie `00017` with three measurements. For details on supported layouts and measured performance, see the [task guide](../../README.md) and [evaluation dashboard](../CurrentState/index.html).
