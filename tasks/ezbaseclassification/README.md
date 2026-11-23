# ezbaseclassification

Place sample product files in [DirtyInputData](input/DirtyInputData/). Local input files are ignored by Git. The first Teacher session profiles those files to establish the input formats and product groups.

The [task specification](TASK_SPEC.md) is a copy of the current product-classification specification with this task's identity and paths. [Task State](TASK_STATE.json) records the independent baseline setup and future sessions.

## Teacher session

The [CurrentState dashboard](deliverables/CurrentState/index.html) shows the input inventory, measured experiment progress, and Teacher decisions. The [first session report](deliverables/CurrentState/session-teacher-30m-20261123.html) covers the 30-minute baseline. The [two-hour session report](deliverables/CurrentState/session-teacher-hill-20261123.html) covers the source breadth and adaptation experiments.

The [session archive](experiments/evaluations/teacher-30m-20261123.json) pins the task definition, official catalog, model revision, experiment configurations and recorded results. Training data and retained checkpoints are referenced by local path and content hash. The authored [Golden Synthetic dataset](datasets/checkdata/goldensynthetic/teacher-breadth-v1.manifest.json) includes separately frozen development and confirmation sets.

The [source-shaped curriculum](datasets/syntheticdata/source-shaped-curriculum-v2.manifest.json) contains 312,968 training records across seven physical file formats. The [long-evidence curriculum](datasets/syntheticdata/source-shaped-long-evidence-curriculum-v1.manifest.json) adds 50,000 physically verified training variants and identifies the exact parent archive. The [25,000-case development set](datasets/checkdata/goldensynthetic/source-shaped-golden-development-v2.manifest.json) and [5,000-case confirmation set](datasets/checkdata/goldensynthetic/source-shaped-golden-confirmation-v2.manifest.json) reserve disjoint catalog families. The [two-hour experiment archive](experiments/evaluations/teacher-hill-20261123.json) records data fingerprints, the measured number of examples reaching each model run, and local checkpoint locations.

The [provisional supplier reference manifest](datasets/checkdata/teacher-provisional-dirty-v1.manifest.json) identifies the local evidence and candidate menus from all nine DirtyInput exports. Replaying a run requires the recorded input hashes, immutable model revision, and the implementation that matches its configuration. Historical implementations for this session are retained in the [source snapshots](experiments/snapshots/teacher-hill-20261123/).

The dashboard's Model progress section reads reviewed counts from the session archives. Register future comparisons in [quality-history.json](experiments/quality-history.json). Use the same chart for runs with identical evaluated products and settings, and add a chart when the cohort changes. To refresh the dashboard from the repository root, run `PYTHONPATH=. python tasks/ezbaseclassification/tools/teacher.py dashboard`.

The [DirtyInput-grounded Golden Synthetic panel](datasets/checkdata/goldensynthetic/dirtyinput-grounded-golden-55k-v1.manifest.json) freezes 50,000 exact references and 5,000 review controls. Its category and format scope comes from the nine fingerprinted supplier exports. The manifest lists verified normalized inputs, frozen candidate menus and 250-product batches for `hill_evaluate.py`. Use the same batch and retrieval policy for each checkpoint comparison and retain the scored product IDs before moving to a new batch. Keep the reserved catalog families out of future training draws.
