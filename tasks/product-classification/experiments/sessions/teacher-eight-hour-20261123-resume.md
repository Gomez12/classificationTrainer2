# Eight-hour product classification Teacher session

The [session start record](teacher-eight-hour-20261123-start.json) authorizes eight hours with a fifteen-minute review interval. It pins the framework and task specifications, central allowlist, nine local article sources, the four EZ-base workbooks, and the exact recommended classification package. The catalog and DirtyInput bytes match the previous session.

## Resume a Teacher review

Read the session progress reference in [Task State](../../TASK_STATE.json) and inspect the latest run request, log, and result. The [live report](../../deliverables/CurrentState/session-teacher-eight-hour-20261123.html) reflects results reported by the bounded worker. The [evaluation archive](../evaluations/teacher-eight-hour-20261123.json) reflects recorded Teacher decisions. The [source snapshot manifest](../snapshots/teacher-eight-hour-20261123/manifest.json) identifies implementations replaced after a run. Use the source whose fingerprint matches the sealed run configuration.

Complete the outstanding review before choosing another hypothesis. The active worker exits at the review checkpoint. Do not dispatch another worker before recording the outcome, reviewed examples, and the reason for the next experiment. The session wall deadline remains the one stored in the start record.

## Independent source evidence

The third blind draw checks all 30,000 reserved DirtyInput keys and excludes 203 previously reviewed keys. It contains 160 articles across seven exports and 158 independent evaluation groups after grouping near-identical evidence. Teacher reviews were prepared from normalized article information and official catalog entries before model inference. Supplier outcomes remained masked. The 113-record development split comprises 62 provisional exact outcomes, 21 insufficient-evidence controls, and 30 unresolved labels. The 47-record confirmation split comprises 27 provisional exact outcomes, seven controls, and 13 unresolved outcomes. Their family coverage is 55 and 26 respectively, with 77 families total. Original normalized inputs and input exports remain in local storage under the registered fingerprints.

## First measurements

- A replay of 203 archived paired native cases identified 145 provisional exact labels. The reference missed the whole family on 58, offered only a member of the family on 11, offered the exact leaf and failed to issue it on 44, and issued it correctly on 32.
- At width eight the independent article-role index offered 94 exact categories over 145 eligible historical examples. The sealed pipeline offered 76. The union of broader deterministic views offered 116.
- With identical model weights and eight response positions on the second DirtyInput cohort, the independent role shortlist had 17 correct and 14 wrong classifications, against 15 and 16 for the reference across 72 eligible cases. Earlier Golden Synthetic development had zero and two correct among 29 eligible cases. The new search remains experimental.
- The synthetic training audit selected 1,507 independently grouped articles across 31 branches. It produced 493 difficult offered-choice examples and 94 genuinely insufficient evidence controls, with evaluation families excluded. New experimental LoRA work uses the exact registered curriculum and the sealed local model revision.
