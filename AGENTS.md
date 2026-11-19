# Repository instructions

## Language

Use English for all code, code-related content, and formal documentation. Conversations, user interfaces, and data may use the user's language.

## Teacher sessions

When the user asks to run a session, including requests phrased as “een sessie draaien,” treat it as a Teacher session.

1. Identify the intended task with certainty from the request and established context. Consult [PROJECT_INDEX.json](PROJECT_INDEX.json) if needed. If any doubt remains, ask the user to confirm the task and wait for their reply before starting.
2. Once the task is clear, read and follow [framework/TEACHER_SPEC.md](framework/TEACHER_SPEC.md) and the selected task's `TASK_SPEC.md` for the entire session.
3. Stay actively involved as the Teacher and launch one run at a time. Limit automation to executing the current run and reporting its measurements.
4. After each run, personally inspect the results and representative errors. Share your assessment with the user. Use the observed evidence to choose the next hypothesis or decide to stop. Explain and record that decision before starting another run.
5. If the active Teacher turn is interrupted, let the current bounded run finish and pause at the review checkpoint. Resume the review before launching another run.

### EZ-base Product Classification

- Profile added or changed DirtyInput exports before choosing the first run.
  Record article and group counts, languages, formats and ingestion gaps.
  Prioritize gaps by the coverage they unlock. Start sampling the sources
  that are already readable.
- Expand Golden Synthetic coverage by independent product group first.
  Set quotas for underrepresented families, sources, formats and languages.
  Prefer one or two cases per group before adding variants. Keep translations
  and related articles in the same dataset split. Use supplier annotations as
  sampling hints and verify expected outcomes against the catalog and evidence.
- Use roughly 90% group-weighted overall exact level-4 correctness on a broad
  development panel as a signal to expand. Count abstentions on eligible cases
  as misses. Below that guide, keep broadening and prioritize recurring errors
  across families, ingestion failures and invalid outputs.
- Compare baseline and challenger on compact, matched panels during exploration.
  Reuse baseline predictions when all relevant fingerprints match. Run the
  required frozen confirmation for improvement claims and release decisions.
- At each Teacher review, report newly covered groups and families, paired
  cases per minute and the main bottleneck. Use those results to choose
  the next bounded run.
