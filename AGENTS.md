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
