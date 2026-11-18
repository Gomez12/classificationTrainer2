# 0001 Task and release boundaries

Accepted in framework 2.0.0.

Use a shared file-backed CLI for preparation, run journaling, model authorization, and release verification. A task owns its dataset keys, metrics, release gates and model pipeline. A task bundle carries its own command, schemas, resources and dependency pins and can execute in isolation.

Git identifies source revisions and retains previous bundles. Large assets use exact upstream revisions or local checksum-addressed storage. Runtime artifacts can be installed side by side and selected through a stable pointer after an explicit reviewed decision. This allows hundreds of task inputs to remain local and independent of Git while keeping runs identifiable.
