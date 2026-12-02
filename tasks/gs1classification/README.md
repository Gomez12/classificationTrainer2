# GS1 Product Classification and Trade Item Enrichment

Place supplier exports in [input/DirtyInputData](input/DirtyInputData/). Place review examples with known outcomes in [input/GoldenInputData](input/GoldenInputData/). Input files and protected case content are ignored by Git. The [task specification](TASK_SPEC.md) defines the result contract and evaluation approach.

## Experimental classifier

Run from the repository root on the Teacher CUDA environment.

```bash
tasks/gs1classification/deliverables/Cliscript/classify-gs1 \
  tasks/gs1classification/input/DirtyInputData/wd40.xml --limit 10
```

The CLI emits one JSON object per parsed article. It deterministically reads Webshop and WebShopXML, the supplied tabular export layouts, and supported members inside ZIP archives. The Festo PDF provides series-level information and remains a source diagnostic for article-level inference.

The LFM3 query encoder was fine-tuned with synthetic and verified supplier examples to rank the full GPC catalog. A semantic verifier compares the best candidates using the official descriptions. Add `--draft-enrichment` to request learned experimental brick attributes, net content and gross weight. These values can require human review, especially where pack sizes, capacities and shipping quantities appear together.

## Benelux DIY requirements

Look up fixed and brick-specific requirements, picklists and local dependencies from the official workbook.

```bash
python tasks/gs1classification/tools/requirements.py 10003181
```

Add `--requirements-profile benelux-diy-3.1.37.2 --target-market 528` to the classifier for a Dutch DIY evidence-gap preview. The Belgian and Luxembourg target market codes are `056` and `442`. Confirm the selected profile for the intended recipient before submitting data. The preview handles a subset of GS1 validation and keeps remaining dependencies visible.

## References and reproducibility

The [reference inventory](references/README.md) documents official publications and restoration. [The experimental manifest](deliverables/agenttrained/manifest.json) records the model revision, adapter checkpoints, catalog index and checksums. Models, dependencies installed for this task, caches, experiment artifacts and protected predictions are under this task's `assets/`. Keep those assets with the task when moving the experimental runtime. The Python, CUDA and Torch environment are supplied by the host.

[Current State](deliverables/CurrentState/index.html) records the session results and limitations.
