# GS1 WebTest

## Apple Silicon Mac

Use macOS 14 or later. Extract the WebTest archive and open the `gs1classification` directory in a native Apple Silicon terminal. The archive includes native arm64 builds of uv and Python 3.12, an offline wheel bundle, the experimental model and the pinned GS1 references. The launcher creates the virtual environment and cache inside the extracted task directory.

```sh
./deliverables/WebTest/start.command
```

Open [http://127.0.0.1:3942](http://127.0.0.1:3942). On first launch, uv builds `.venv/runtime-macos-arm64/` from the local bundle. The classifier uses Metal (MPS) when available. Use `--device cpu` to run on the CPU, or `--device mps` to require Metal. CPU inference can take longer. Stop the server with Ctrl+C or add `--port 3943` to use another port.

## Linux with NVIDIA CUDA

Use the same command with `uv` on PATH. The launchers share a task-local Python 3.12 environment at `.venv/runtime/`. On first launch, uv installs the pinned CUDA PyTorch build. The uv cache and any interpreter download stay under `assets/`.

Enter an article manually or upload XML, TXT, TSV, CSV, XLSX or ZIP. Use [example.xml](example.xml) for a sample. Each run accepts up to 10 MB and streams up to 100 result records. Inspect the proposed brick, attributes, trade item fields and review items, or download the received results as JSON.

Enable draft enrichment to propose experimental attribute and quantity values. Select a Benelux target market to preview DIY requirements. A run starts a fresh CLI process and loads the candidate from the task's local assets. The first result may take several seconds.

The server binds to loopback and uses temporary files under the task's `assets/webtest/` directory. Model, reference and runtime requirements are described in the [task guide](../../README.md).
