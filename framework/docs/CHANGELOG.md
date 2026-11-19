# Framework history

## Unreleased

Experiment runners can enforce an absolute wall-clock deadline alongside active
runtime budgets. The runner checks the deadline before starting the process and
again while waiting for it, including when the host resumes after a pause.

## 2.0.1

Keep the three-hour default and require an explicit, matching user-authorized limit for longer sessions. Experiment records carry both their session budget and any per-run limit.

## 2.0.0

Initial implementation of the Teacher methodology with independent task initialization, session checks, run journaling, dataset integrity primitives, immutable release verification, and static reporting.
