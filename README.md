# Teacher / AgentTrained

The Teacher develops and evaluates task-specific AgentTrained bundles. Each bundle has a standalone command, request and result contracts, and an immutable model or artifact reference.

- [Teacher specification](framework/TEACHER_SPEC.md)
- [Workflow and task creation](framework/methodology/WORKFLOW.md)
- [Central model allowlist](framework/config/allowed_models.yaml)
- [Project index](PROJECT_INDEX.json)

The framework CLI runs on Python 3.11 or newer. Start a session with `python -m framework prepare <task-id>` and review the task state and recorded source changes. Task guides document their own training and runtime dependencies.
