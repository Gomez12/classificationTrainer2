# EZ-base manual web test

Run from the repository root on an Apple Silicon Mac with Bun, the training environment at `.venv`, and the local model, adapter, and catalog files.

```sh
bun tasks/ezbaseclassification/deliverables/WebTest/server.ts
```

Open [http://127.0.0.1:3939](http://127.0.0.1:3939). Use Ctrl+C in the terminal to stop the server.

- Enter a product ID and text under **Eén artikel**. The interface wraps the two fields in the CLI's JSON input format.
- Under **Bestand**, choose a supported file of up to 10 MB. The example is a two-article WebshopXML file. Results appear as the agent emits them, and the JSON download contains all received articles in input order.
- The result card displays the catalog hierarchy and IDs, or the reason the agent returned for review or failure. The JSON view shows the complete original result object.

Both forms invoke the existing [Cliscript launcher](../../../product-classification/deliverables/Cliscript/README.md) with `--input` and select the [local preview entry point](../Cliscript/classify.py). The preview reads the selected checkpoint and verified catalog from `TASK_STATE.json`. It uses the Context 912 adapter, eight fused candidates, and the measured position-dependent margins on CPU. The header shows the selected model and catalog, and the result's `ModelVersion` and `ClassificationVersion` record what produced it. Restart Bun when switching to a newly verified reference.

Set `PORT` to use another local port. The CLI loads the model per request. Runtime errors appear in the server terminal.

To test the portable launcher itself, set `EZBASE_AGENT` to the `ezbase-agent` executable before startup. Its JSON Lines output is also supported. The portable launcher reported a home-directory lookup error during model initialization on this machine.
