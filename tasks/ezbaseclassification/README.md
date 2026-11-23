# ezbaseclassification

Place sample product files in [DirtyInputData](input/DirtyInputData/). Local input files are ignored by Git. The first Teacher session profiles those files to establish the input formats and product groups.

The [task specification](TASK_SPEC.md) is a copy of the current product-classification specification with this task's identity and paths. [Task State](TASK_STATE.json) records the independent baseline setup and future sessions.

## Teacher session

The [CurrentState dashboard](deliverables/CurrentState/index.html) shows the input inventory and measured experiment progress. The [session report](deliverables/CurrentState/session-teacher-30m-20261123.html) records the first 30-minute session, including the Teacher review after each run.

The [session archive](experiments/evaluations/teacher-30m-20261123.json) pins the task definition, official catalog, model revision, experiment configurations and recorded results. Training data and retained checkpoints are referenced by local path and content hash. The authored [Golden Synthetic dataset](datasets/checkdata/goldensynthetic/teacher-breadth-v1.manifest.json) includes separately frozen development and confirmation sets.
