# Classification transfer Teacher session

The scheduled session ran from 21:17:47 to 23:17:47 UTC on 22 November 2026. The start record pins the task definition, central model allowlist, LFM3 revision, nine DirtyInput files and four publisher workbooks. All inputs and the EZ-base catalog snapshot reproduced their previous keys and content. The baseline package is `v0.4.44-verified-tool-function-rc.1`.

## Recover the session

- Session state and personal run reviews are recorded in [the evaluation archive](../evaluations/teacher-scale-transfer-20261122.json). The dated run configurations and journals identify the implementation hashes, seeds, runtime and deadlines.
- [Source snapshots](../snapshots/teacher-scale-transfer-20261122/manifest.json) supply content-matched variants of changed tools. Restore the configured source and complete dependency versions before comparing a replay.
- [The session start artifact](teacher-scale-transfer-20261122-start.json) identifies the source, catalog and data inventories inherited at session start. The local artifact folder is `.artifacts/teacher-scale-transfer-20261122`.
- Register the active review before launching one new bounded run. Review finished at roughly 15-minute intervals at most. Code can execute individual runs, write telemetry and stop at the checkpoint. The Teacher chooses and records each following experiment.
- The active state, recommended package and newest session ID are located in [Task State](../../TASK_STATE.json). The session report is in [Current State](../../deliverables/CurrentState/session-teacher-scale-transfer-20261122.html).

## Evaluation inventories

- The previous three group pool manifests cover 300,000 unreviewed candidate training groups and 30,000 reserved evaluation groups. This session drew 96 disjoint source identities after excluding 107 previously reviewed groups. Two related trouser variants were assigned to one evaluation group. The second cohort spans 95 evaluated groups across seven DirtyInput sources. Its 72 provisional exact references cover 67 catalog families. Eighteen references are unresolved and six require more product information.
- [The native comparison](../evaluations/teacher-scale-transfer-20261122-native-development.json) records the paired predictions and denominators. The corresponding `scale-transfer-native-source-*.json` manifests in [native reviews](../candidates/native/) identify the private snapshots and original locators. References were reviewed using source evidence and the official catalog before model predictions were available. The native results are provisional Teacher judgments.
- Source evidence remains under `.artifacts` and `input/DirtyInputData`. Git contains hashes, metadata, rationales and fabricated articles. Replaying new native evaluations requires the original snapshot bytes matching the registered SHA-256.
- The `source-evidence-boundaries-v1` Golden Synthetic development and confirmation manifests each contain 36 records and 29 disjoint groups in four languages and four input formats. A [human-authored source file](../candidates/label-coverage/source-evidence-boundaries-v1.tsv) gives explicit evidence and rationale for every main case. [The exclusions snapshot](../candidates/label-coverage/source-evidence-boundaries-v1-excluded-families.json) captures the group and family boundary at publication.

## Training and checkpoint restoration

- `source-scale-entailment-v2-audited` has 3,218 support judgments across 1,570 synthetic product groups. It drops uncertain synthetic sibling negatives and ambiguous generic accessory templates. Its 500-step fit retained checkpoints at steps 240 and 500.
- `source-scale-matched-entailment-v3` has 2,317 support judgments across 993 synthetic groups. The learning recipe compares a supported and rejected category on the same article as one update. It also includes separate missing-evidence comparisons. Future training must reapply the catalog-family and evidence exclusions whenever a new development or protected reference set is registered.
- The small adapter manifests under [experimental artifacts](../artifacts/) list the original path, model revision, training data and weights by hash. Restore the listed checkpoint files at the relative local path and verify each fingerprint. A reusable upstream model download must match the immutable reference in the sealed release manifest.

The third fit optimized sold-item search phrases. It used the 1,436-article `explicit-catalog-scope-query-v1-train` inventory and kept 210- and 420-update model weights. The 133 added examples cover 41 groups that share official English labels across different hierarchies. A source case supplies the extra distinguishing evidence or explicitly leaves the scope unclear. The Git parent before publishing this new corpus contains the prior family inventory used to audit its additions.

## Transfer findings

The existing broad classification checkpoint issued 20 exact labels among 72 provisional targets on the second native draw, compared with 15 from the recommendation. Wrong labels rose from 16 to 29. On the independently authored confirmation panel, both models assigned one of 29 eligible classes correctly and reviewed all seven insufficient controls. The fitted model incurred three more wrong assignments.

The two matched support checkpoints rejected additional wrong labels at the fitted threshold. On the separate 107-article draw, the fixed threshold discarded six of nine previously correct semantic decisions. Reranking the full original shortlist issued no new exact result on the second draw. Its median fresh model time was roughly eight seconds per semantic article.

The earlier scope-query checkpoint increased native shortlist recall from 19 to 20 of 27 exact targets on the fixed-width development subset and kept all three insufficient-evidence articles from producing search queries. Retrying the sealed classifier on changed candidate lists issued no new exact label.

Guarded token-prefix reuse reduced verifier scoring time from 89.95 to 59.85 seconds on 12 further native articles with 96 candidate scores. Five records required full recomputation. All threshold decisions and first choices matched the ordinary scorer. Replaying the previously changed threshold case triggered the fallback and restored all eight ordinary scores. This optimization is experimental.

The recommended experimental reference is `v0.4.44-verified-tool-function-rc.1`. The query and verifier weights are retained as experimental artifacts with their directly measured tradeoffs.

The independent sealed CLI validated two classified results, one review and one invalid input. All four satisfied the schema and traceability checks. The artifact check verified eleven dataset files, six new checkpoints and the immutable model revision.
