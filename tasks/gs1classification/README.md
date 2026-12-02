# GS1 Product Classification and Trade Item Enrichment

Place supplier exports in [input/DirtyInputData](input/DirtyInputData/). Place review examples with known outcomes in [input/GoldenInputData](input/GoldenInputData/). Input files and protected case content are ignored by Git. The [task specification](TASK_SPEC.md) defines the result contract and evaluation approach.

## Experimental classifier

On Linux, run from the repository root with `uv` on PATH. The launcher creates `.venv/runtime/` inside the task and installs its pinned CUDA build of PyTorch on first use. Apple Silicon uses the offline runtime supplied with WebTest.

```bash
tasks/gs1classification/deliverables/Cliscript/classify-gs1 \
  tasks/gs1classification/input/DirtyInputData/wd40.xml --limit 10
```

The CLI emits one JSON object per parsed article. It deterministically reads Webshop and WebShopXML, the supplied tabular export layouts, and supported members inside ZIP archives. The Festo PDF provides series-level information and remains a source diagnostic for article-level inference.

The LFM3 query encoder ranks the full GPC catalog using learned supplier prototypes and official definitions. A semantic verifier scores the best candidates, and a separately trained evidence model can abstain on underspecified records. Add `--draft-enrichment` to request experimental brick attributes, net content and gross weight. The quantity adapter uses literal source values and units, including units stored as XML property metadata. Review the scope where pack sizes, capacities and shipping quantities appear together.

## Benelux DIY requirements

Look up fixed and brick-specific requirements, picklists and local dependencies from the official workbook.

```bash
tasks/gs1classification/tools/runtime-python tasks/gs1classification/tools/requirements.py 10003181
```

Add `--requirements-profile benelux-diy-3.1.37.2 --target-market 528` to the classifier for a Dutch DIY evidence-gap preview. The Belgian and Luxembourg target market codes are `056` and `442`. Confirm the selected profile for the intended recipient before submitting data. The preview handles a subset of GS1 validation and keeps remaining dependencies visible.

## References and reproducibility

The experimental manifest records the model revision, adapter checkpoints, catalog index and checksums. Models, dependencies, caches, experiment artifacts and protected predictions are under this task's `assets/`. Keep those assets and the pinned references with the task when moving the runtime. The task manages its Python environment and PyTorch dependencies locally. [Experimental manifest](deliverables/agenttrained/manifest.json) · [Reference inventory](references/README.md)

[Current State](deliverables/CurrentState/index.html) records the session results and limitations.

## WebTest

Use the [local WebTest](deliverables/WebTest/README.md) for the Apple Silicon and Linux launchers, manual entry, supplier file uploads and JSON download.
