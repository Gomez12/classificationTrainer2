# Teacher / AgentTrained

The Teacher develops and evaluates task-specific AgentTrained bundles. Each bundle has a standalone command, request and result contracts, and an immutable model or artifact reference.

- [Teacher specification](framework/TEACHER_SPEC.md)
- [Workflow and task creation](framework/methodology/WORKFLOW.md)
- [Central model allowlist](framework/config/allowed_models.yaml)
- [Project index](PROJECT_INDEX.json)

The framework CLI runs on Python 3.11 or newer. Start a session with `python -m framework prepare <task-id>` and review the task state and recorded source changes. Task guides document their own training and runtime dependencies.

## Tasks

- [Multilingual Product Classification](tasks/product-classification/README.md) has a runnable, offline EZ-base release candidate. See the [dashboard](tasks/product-classification/deliverables/CurrentState/index.html) and [bootstrap session report](tasks/product-classification/deliverables/CurrentState/session-bootstrap.html) for the synthetic comparisons and release decision.
- [ezbaseclassification](tasks/ezbaseclassification/README.md) is an independent task initialized for user-supplied DirtyInput files.
- [ETIM Product Classification and Feature Extraction](tasks/etimclassification/README.md) is initialized for product exports and versioned ETIM catalogs.
