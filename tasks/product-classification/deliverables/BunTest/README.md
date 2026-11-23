# EZ-base portable quality test

Copy the entire `ezbase-agent-macos-arm64` directory to a writable location on an Apple Silicon Mac. It includes the compiled Bun executable, Python dependencies, LFM3-1.7B checkpoint, and the exact EZ-base catalog and runtime from `v0.4.49-position-balanced-rc.2`. The checkpoint and dependencies account for approximately 4 GB. The compiled executable uses the macOS `sandbox-exec` utility.

```sh
cd /path/to/ezbase-agent-macos-arm64
./ezbase-agent --input "/path/to/your/products.xlsx"
```

The executable also works by absolute path from another working directory. Supply one regular file, using the same formats as AgentTrained, including JSON, JSON Lines, CSV, TSV, XLSX, XML, TXT, and supported ZIP archives. Dutch catalog descriptions are requested. The first model-based result can take longer while the checkpoint loads.

Stdout emits one complete schema-validated JSON object per product, in input order. Stderr shows the results-file location and runtime diagnostics. Each invocation creates its own `run-*/results.jsonl` inside the package and keeps temporary data and model caches in that same run directory. A stopped process can leave a partial results file. To evaluate a file again, start another invocation.

The classifier runs offline. Its sandbox permits reading the selected input, local package files, and required system resources. It restricts file writes to the invocation's run directory. A shell-level output redirect is performed by your shell. The bundled model license is in `local-model/LICENSE`.

The quality test uses the experimental candidate with the highest exact count on the current common DirtyInput benchmark. The model and the classification policy are the sealed version used in that benchmark. The JSON Lines wrapper changes how results are emitted.

## Rebuild in the source repository

With the sealed candidate and exact model files already present in the local artifact store, run from the repository root.

```sh
.venv/bin/python tasks/product-classification/deliverables/BunTest/build.py
```

The builder requires the project's pinned Python dependencies and an installed Bun compiler. It places the copyable package in this directory. The production release and local artifact store continue to provide their original files.
