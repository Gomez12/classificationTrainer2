# ezbaseclassification

Place sample product files in [DirtyInputData](input/DirtyInputData/). Local input files are ignored by Git. The first Teacher session profiles those files to establish the input formats and product groups.

The [task specification](TASK_SPEC.md) is a copy of the current product-classification specification with this task's identity and paths. [Task State](TASK_STATE.json) records the independent baseline setup and future sessions.

## Task-local artifacts

EZ-base keeps its pinned model in `assets/models/`, its checkpoints, catalogs and experiment outputs in `assets/sessions/`, and its task-specific Python packages in `assets/python/`. Supplied data and tracked references remain in `input/` and `references/`. The task uses the repository's shared framework and runtime code along with the host's Python, PyTorch and CUDA installation. Copy `assets/` separately when moving the task to another checkout because the large files are excluded from Git.

Use the task launcher to resolve archived paths and load the task-local model and Python packages.

```sh
./tools/ezbase dashboard
./tools/ezbase tool teacher_wide_numeric.py /absolute/path/to/experiment.json
```

Historical receipts retain their original paths and checksums. The framework maps available legacy EZ-base artifacts to the task's asset directory. Some older reports refer to releases and datasets that were already missing before migration.

## Teacher session

Use **200 level-4 candidates** for EZ-base fine-tuning, development evaluation, and frozen confirmation. The numeric route scores candidates 1 through 200 with a separate review option 0. Keep the candidate paths and order identical across comparison arms. The versioned [Teacher candidate policy](experiments/configs/wide-numeric-teacher-policy-v1.json) records this default.

The [CurrentState dashboard](deliverables/CurrentState/index.html) shows model quality, training outcomes, and progress through the catalog. The [report archive](deliverables/Reports/index.html) retains the detailed session pages. The [first session report](deliverables/Reports/session-teacher-30m-20261123.html) covers the 30-minute baseline. The [two-hour session report](deliverables/Reports/session-teacher-hill-20261123.html) covers the source breadth and adaptation experiments.

The [session archive](experiments/evaluations/teacher-30m-20261123.json) pins the task definition, official catalog, model revision, experiment configurations and recorded results. Training data and retained checkpoints are referenced by local path and content hash. The authored [Golden Synthetic dataset](datasets/checkdata/goldensynthetic/teacher-breadth-v1.manifest.json) includes separately frozen development and confirmation sets.

The [source-shaped curriculum](datasets/syntheticdata/source-shaped-curriculum-v2.manifest.json) contains 312,968 training records across seven physical file formats. The [long-evidence curriculum](datasets/syntheticdata/source-shaped-long-evidence-curriculum-v1.manifest.json) adds 50,000 physically verified training variants and identifies the exact parent archive. The [25,000-case development set](datasets/checkdata/goldensynthetic/source-shaped-golden-development-v2.manifest.json) and [5,000-case confirmation set](datasets/checkdata/goldensynthetic/source-shaped-golden-confirmation-v2.manifest.json) reserve disjoint catalog families. The [two-hour experiment archive](experiments/evaluations/teacher-hill-20261123.json) records data fingerprints, the measured number of examples reaching each model run, and local checkpoint locations.

The [provisional supplier reference manifest](datasets/checkdata/teacher-provisional-dirty-v1.manifest.json) identifies the local evidence and candidate menus from all nine DirtyInput exports. Replaying a run requires the recorded input hashes, immutable model revision, and the implementation that matches its configuration. Historical implementations for this session are retained in the [source snapshots](experiments/snapshots/teacher-hill-20261123/).

The dashboard's Model progress section reads reviewed counts from the session archives. Register future comparisons in [quality-history.json](experiments/quality-history.json). Use the same chart for runs with identical evaluated products and settings, and add a chart when the cohort changes.

The [DirtyInput-grounded Golden Synthetic panel](datasets/checkdata/goldensynthetic/dirtyinput-grounded-golden-55k-v1.manifest.json) freezes 50,000 exact references and 5,000 review controls. Its category and format scope comes from the nine fingerprinted supplier exports. The manifest lists verified normalized inputs, frozen candidate menus and 250-product batches for `hill_evaluate.py`. Use the same batch and retrieval policy for each checkpoint comparison and retain the scored product IDs before moving to a new batch. Keep the reserved catalog families out of future training draws.

The [million-record training curriculum](datasets/syntheticdata/dirtyinput-grounded-training-million-v2.manifest.json) provides the combined normalized archive and smaller training shards. For a later fit, bind the manifest's `path`, `sha256` and `records` as the training input. Use the [held-out family and caption guard](datasets/checkdata/million-training-exclusions-v1.manifest.json) for training selection and check both its families and blocked catalog leaves when preparing distractors. The individual shards retain their exact-label and review-control counts for deliberate sampling.
