# Multilingual Product Classification

[Task definition](TASK_SPEC.md) · [Persistent state](TASK_STATE.json) · [Candidate runtime](deliverables/agenttrained/README.md) · [Pi-agent integration](deliverables/Cliscript/README.md) · [Current State](deliverables/CurrentState/index.html)

The current candidate targets the EZ-base catalog in Dutch, German, English and French. Inputs and protected labels are local and ignored by Git. Bootstrap ran with no files supplied in either input directory.

## Start or resume

From the repository root, create a Python 3.11 environment and install the runtime lockfile. Choose the source bundle or extract its tagged version. Provision the model through its own fetcher for reproducibility.

```sh
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python tasks/product-classification/deliverables/agenttrained/requirements.lock.txt
task=tasks/product-classification
bundle="$task/deliverables/agenttrained"
model="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
.venv/bin/python "$bundle/model/fetch.py" "$model"
.venv/bin/python -m framework prepare product-classification
.venv/bin/python "$task/tools/catalog.py"
.venv/bin/python "$bundle/classify.py" --model-dir "$model" --input "$bundle/examples/synthetic-products.json"
```

Compare the catalog refresh with the snapshot pinned by the candidate. The refresh stores a versioned catalog under `references/catalogs`. It checks all four publisher workbooks and never rewrites the deployed bundle. Keep the reported workbook hashes and review catalog compatibility before creating a new candidate. The normalized snapshot is retained in Git for local reproducibility. No redistribution license was found in the workbook metadata.

## Experiments and evaluation

The bootstrap run definitions and journals live under `experiments/configs` and `experiments/runs`. The independent synthetic development and confirmation suites are built from the reviewed TSV sources. The saved training run used a rank-8 LoRA on two projections in layer 22, with seed 14027 and 24 optimizer steps. Calibration was investigated with decision-margin ablations. Scores remain uncalibrated.

For a Teacher-reviewed session, use the live report linked from
[the CurrentState dashboard](deliverables/CurrentState/index.html).
`TASK_STATE.json` points to the active progress and the last archived review.
`tools/run_teacher_iteration.py` executes the single configuration selected for
the current interval. At the checkpoint, use the run configuration and journal,
the paired measurements, and the local diagnostic records to review the result
before deciding whether to run another experiment.

The supplier-shaped Golden Synthetic Data v2 sets cover Dutch, German, English
and French articles in workwear, PPE, maintenance and tools. The manifests beside
the JSONL files record coverage, catalog paths and split checks. The comparison
worker replays the cases through XLSX, WebshopXML and JSON readers and reports
exact outcomes by format, language and product segment. The frozen confirmation
groups remain separate from development and training cases.

The supplier sample v3 contains 4,929 synthetic records, equivalent to about
10% of the 49,286 articles in the three local DirtyInputData exports. Source
and catalog-family quotas follow observed article counts. Within each family,
some cases exercise additional catalog siblings. The development and frozen
confirmation splits keep equivalent leaf labels in one group. Unresolved
catalog duplicates are flagged and excluded from exact and abstention scoring.

The sample generator uses supplier annotations only to approximate the mix.
It constructs product evidence from the pinned catalog and synthetic fields.
The local profile used for the published files is at
`.artifacts/teacher-sample-20261118/source-profile.json`. Reproduce the corpus
with `tools/supplier_sample.py --profile <archived-profile> --generate`. The
manifest files record per-source, per-group and evidence-style coverage. The
four maintenance cases reflect the smaller real export, so that source cannot
support a separate quality estimate from this corpus.

The November 19 Teacher session scored the complete v3 confirmation split in
disjoint paired panels. The [session report](deliverables/CurrentState/session-teacher-confirmation-20261119.html)
records overall and grouped results, separately from the supplier broad-type audit.
The maintenance boundary sets deliberately add rare export coverage without
changing the original sample distribution. Their manifests record the distinct
development and confirmation groups.

Use a new run ID and unique output path for a new experiment. Keep the same session ID across runs within a session. The original semantic fusion development run used a margin of 0.5. Its recorded ablation at 1.0 informed the frozen confirmation candidate. Change the policy in a separate experimental bundle to rerun earlier thresholds. The CLI and configuration entry points are documented in the [framework workflow](../../framework/methodology/WORKFLOW.md).

```sh
.venv/bin/python "$task/tools/evaluate.py" semantic-fusion --model-dir "$model" \
  --dataset "$task/datasets/checkdata/goldensynthetic/confirmation-v1.jsonl" \
  --output "$PWD/.artifacts/reproduced-confirmation.json"
.venv/bin/python "$task/tools/report.py"
```

For protected evaluation, put independently reviewed examples in `datasets/checkdata/golden/verified.jsonl` and invoke the evaluator with `--split protected --dataset PATH`. Each row needs `id`, `group`, `evidence_key`, `label_status` set to `verified`, reviewer and source information in `provenance`, `expected` as the full catalog path or null if the reviewer confirms abstention, `language`, `completeness` and raw product `input`. Save protected report output under `.artifacts` for private evaluation. All borderline labels need separate review. Audit translations and equivalence groups before training. The current synthetic corpora were authored independently of any actual products.

Candidate status and the release decision are recorded with the bundle manifest. The generic release manager was tested with a two-release install, promotion and rollback fixture. A task-specific stable pointer will be created only after that task's release gates pass.

## Run the position-balanced experimental package

With the verified base bundle and pinned model available in the local artifact
store, reconstruct the position-balanced package from its reviewed session.
The wrapper and Pi extension can use the resulting bundle. The standalone
tests, catalog checks, offline CLI and Pi 1.5.2 smoke test passed.
[Package manifest](experiments/candidates/role-comparison/v0.4.49-position-balanced-rc.2.manifest.json)

```sh
task=tasks/product-classification
export PYTHONPATH="$PWD:$PWD/$task/tools"
bundle=$(.venv/bin/python -B "$task/tools/build_position_balanced_candidate.py" teacher-eight-hour-20261123 45)
model="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
export AGENTTRAINED_BUNDLE="$bundle"
export AGENTTRAINED_MODEL_DIR="$model"
.venv/bin/python -B "$bundle/classify.py" --input "$bundle/examples/synthetic-products.json"
```

On 264 matched DirtyInput articles across nine exports, this package increased
exact level-four results from 55 to 60 of 173 provisional Teacher references.
Median Apple MPS processing time changed from 1.59 to 3.48 seconds per article.
The package remains experimental. [Matched benchmark](experiments/evaluations/teacher-eight-hour-20261123-position-balanced-native-53.json)

The learned-review package keeps the same two searches and uses the fitted
180-update comparator for the final category or review choice. It reproduced
all 65 independently measured outcomes, including two review improvements,
and passed the offline Pi 1.5.2 test. Its manifest pins the base model and
the separate comparator weights. [Learned-review manifest](experiments/candidates/role-comparison/v0.4.50-learned-review-rc.1.manifest.json)

```sh
bundle=$(.venv/bin/python -B "$task/tools/build_learned_review_candidate.py" teacher-eight-hour-20261123 73)
export AGENTTRAINED_BUNDLE="$bundle"
.venv/bin/python -B "$bundle/classify.py" --input "$bundle/examples/synthetic-products.json"
```

## Run the experimental evidence candidate

Rebuild the independently tested bundle and invoke its own CLI from the
repository root.

```sh
task=tasks/product-classification
candidate=$(.venv/bin/python "$task/tools/build_evidence_candidate.py")
model="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
AGENTTRAINED_MODEL_DIR="$model" .venv/bin/python "$candidate/classify.py" \
  --input "$task/input/DirtyInputData/wd40.xml"
```

The standalone package combines streaming ingestion and explicit catalog
evidence with the pinned LFM3 ranker. Its measured scope and limitations are in
[the three-hour Teacher session report](deliverables/CurrentState/session-teacher-synthetic-20261118.html).

Run `tools/build_catalog_candidate.py` in the same environment to install the
subsequent v0.4.0 catalog-name experimental bundle. The
[release decision](experiments/release-decisions/v0.4.0-catalog-rc.1.json)
links its applicable measurements and the independent CLI replay.

The newer context-aware v0.4.1 experimental bundle also resolves explicit
footwear grades and maintenance article names with standard suffixes. Set
`candidate` with `.venv/bin/python "$task/tools/build_context_candidate.py"`
to use it in the same standalone command or set `AGENTTRAINED_BUNDLE` for the
CLI wrapper. The [v0.4.1 release decision](experiments/release-decisions/v0.4.1-context-rc.1.json)
records its targeted quality comparisons and 460 paired replay checks.

The supplier evidence candidate v0.4.2 adds mixed-denim handling, explicit
maintenance compounds, and workwear identity with supporting fabric fields.
Build it with `.venv/bin/python "$task/tools/build_supplier_candidate.py"` and
use its printed location for the CLI or the Pi wrapper. The
[v0.4.2 release decision](experiments/release-decisions/v0.4.2-supplier-rc.1.json)
links its tested scope and the compatibility results. The strongest tested
runtime uses the unadapted LFM3 checkpoint. The separately measured
[LoRA checkpoint](experiments/artifacts/lora-roles-v2/manifest.json) remains
available for experiments.

Open [CurrentState](deliverables/CurrentState/index.html) to compare sealed
candidate releases on the same frozen Golden Synthetic cohort. Its DirtyInput
section shows provisional exact matches within each reviewed real cohort and
issued-label coverage for the measured native export scopes. The
[Teacher session report](deliverables/CurrentState/session-teacher-confirmation-20261119.html)
records the run-by-run decisions, model-training results, and evaluation limits.
Regenerate both views from the repository root.

```sh
.venv/bin/python -B tasks/product-classification/tools/report.py --session teacher-confirmation-20261119
```

## Try WebshopXML archive ingestion

The experimental archive bundle accepts a local ZIP containing one WebshopXML
payload and optional macOS metadata. It streams the member without extracting
it and includes the member name in source locators. The specialized path is
bounded to 512 MiB of archive data, a 12 GiB XML member, and an 80-fold
expansion ratio. The generic format limits still apply to standard input and
other ZIP layouts.

```sh
task=tasks/product-classification
bundle=$(.venv/bin/python -B "$task/tools/build_archive_candidate.py" --recover-invalid-archive)
model="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
.venv/bin/python -B "$bundle/classify.py" --model-dir "$model" --input "$task/input/DirtyInputData/Dump-English-webshopxml3.1.xml.zip"
```

[Session results](deliverables/CurrentState/session-teacher-breadth-20261119.html)
record ingestion separately from classification accuracy. The breadth panel
uses synthetic development data across nine catalog branches. The previous
frozen benchmark remains available for comparable release evaluation.
The recovery option keeps malformed compressed data within the normal input
error contract. It builds a separate sealed revision.

## Run the eight-source experimental candidate

The sealed v0.4.4-native-rc.2 candidate also reads legacy supplier WebShopXML
and streamed supplier TSV exports. Its reader identified all 1,687,785 article
records across the eight supplied exports. Each record carries a source
locator. The same article can appear in several exports or languages.

```sh
task=tasks/product-classification
bundle=$(.venv/bin/python -B "$task/tools/build_tabular_candidate.py")
export AGENTTRAINED_BUNDLE="$bundle"
export AGENTTRAINED_PYTHON="$PWD/.venv/bin/python"
export AGENTTRAINED_MODEL_DIR="$PWD/.artifacts/models/lfm3-1.7b/1da06bec6a819da10b54c67e5c90972b46d81871"
"$task/deliverables/Cliscript/classify" --input path/to/products.xml
```

The [release decision](experiments/release-decisions/v0.4.4-native-rc.2.json)
records reader and CLI verification. The
[Teacher session report](deliverables/CurrentState/session-teacher-multisource-20261119.html)
provides classification measurements and the scope of the provisional supplier
references.

## Try the guarded machine candidate

Build v0.4.5-machine-rc.1 with the same dependency and model setup.

```sh
AGENTTRAINED_BUNDLE=$(.venv/bin/python -B "$task/tools/build_machine_candidate.py")
export AGENTTRAINED_BUNDLE
"$task/deliverables/Cliscript/classify" --input "$task/input/DirtyInputData/Makita.xml"
```

The candidate resolves supported machine names and power sources against
the active classification hierarchy. The pinned LFM3 model remains available
for other inputs. The standalone replay matched all 181 reviewed decisions.
The package is experimental. Its [release decision](experiments/release-decisions/v0.4.5-machine-rc.1.json)
documents the measured machine improvement and remaining evaluation scope.

## Try the guarded title and machine package

Build v0.4.6-title-rc.1 from the same task directory and model setup. It
extends the machine candidate with a conservative lookup for corroborated
catalog titles.

```sh
AGENTTRAINED_BUNDLE=$(.venv/bin/python -B "$task/tools/build_title_candidate.py")
export AGENTTRAINED_BUNDLE
printf '%s\n' '{"sku":"sample-01","Name":"Whiteboard","Description":"Whiteboard, magnetisch oppervlak","Language":"nl"}' |
  "$task/deliverables/Cliscript/classify" --format json
```

The [release decision](experiments/release-decisions/v0.4.6-title-rc.1.json)
includes the 96-case standalone replay, native provisional evidence and
remaining material-specific errors.
