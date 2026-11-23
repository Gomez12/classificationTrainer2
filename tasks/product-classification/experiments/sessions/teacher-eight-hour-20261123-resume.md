# Eight-hour product classification Teacher session

The [session start record](teacher-eight-hour-20261123-start.json) authorizes eight hours with a fifteen-minute review interval. It pins the framework and task specifications, central allowlist, nine local article sources, the four EZ-base workbooks, and the exact recommended classification package. The catalog and DirtyInput bytes match the previous session.

## Resume a Teacher review

Read the session progress reference in [Task State](../../TASK_STATE.json) and inspect the latest run request, log, and result. The [live report](../../deliverables/CurrentState/session-teacher-eight-hour-20261123.html) reflects results reported by the bounded worker. The [evaluation archive](../evaluations/teacher-eight-hour-20261123.json) reflects recorded Teacher decisions. The [source snapshot manifest](../snapshots/teacher-eight-hour-20261123/manifest.json) identifies implementations replaced after a run. Use the source whose fingerprint matches the sealed run configuration.

Complete the outstanding review before choosing another hypothesis. The active worker exits at the review checkpoint. Do not dispatch another worker before recording the outcome, reviewed examples, and the reason for the next experiment. The session wall deadline remains the one stored in the start record.

Use the versioned [review command](../../tools/record_teacher_review.py) to save the decision against the current checkpoint. A selection JSON contains the next `round` number and a `review` with `decision`, `assessment`, representative `examples`, and `next_experiment`. Include `spec` and `implementations` to seal the next run, or pass `--review-only` to save the review without a run configuration.

```bash
PYTHONPATH="$PWD" .venv/bin/python tasks/product-classification/tools/record_teacher_review.py \
  teacher-eight-hour-20261123 /path/to/teacher-selection.json
```

The review command records the decision and refreshes the reports. Launch the configuration named in its output explicitly with [run_teacher_iteration.py](../../tools/run_teacher_iteration.py).

## Independent source evidence

The third blind draw checks all 30,000 reserved DirtyInput keys and excludes 203 previously reviewed keys. It contains 160 articles across seven exports and 158 independent evaluation groups after grouping near-identical evidence. Teacher reviews were prepared from normalized article information and official catalog entries before model inference. Supplier outcomes remained masked. The 113-record development split comprises 62 provisional exact outcomes, 21 insufficient-evidence controls, and 30 unresolved labels. The 47-record confirmation split comprises 27 provisional exact outcomes, seven controls, and 13 unresolved outcomes. Their family coverage is 55 and 26 respectively, with 77 families total. Original normalized inputs and input exports remain in local storage under the registered fingerprints.

## First measurements

- A replay of 203 archived paired native cases identified 145 provisional exact labels. The reference missed the whole family on 58, offered only a member of the family on 11, offered the exact leaf and failed to issue it on 44, and issued it correctly on 32.
- At width eight the independent article-role index offered 94 exact categories over 145 eligible historical examples. The sealed pipeline offered 76. The union of broader deterministic views offered 116.
- With identical model weights and eight response positions on the second DirtyInput cohort, the independent role shortlist had 17 correct and 14 wrong classifications, against 15 and 16 for the reference across 72 eligible cases. Earlier Golden Synthetic development had zero and two correct among 29 eligible cases. The new search remains experimental.
- The synthetic training audit selected 1,507 independently grouped articles across 31 branches. It produced 493 difficult offered-choice examples and 94 genuinely insufficient evidence controls, with evaluation families excluded. New experimental LoRA work uses the exact registered curriculum and the sealed local model revision.

## First trained comparison

The first LoRA fit produced 393 optimizer updates touching 393 distinct training groups, including 89 deliberately withheld exact options and 25 insufficient evidence controls. The checkpoints at 198 and 393 used the licensed, pinned LFM3 weights. Checkpoint provenance and optimizer state are recorded under `experiments/artifacts/eight-hour-role-shortlist-v1-step-*`.

The independently authored Golden Synthetic supplement has 24 exact development cases and 36 held-out confirmation cases. Confirmation contains 24 independent exact groups and 12 compatibility-only controls. Both sets cover eight branches, four languages and four formats. The published manifests record the source-language ordering used by the original split.

On paired development data using the same independent role options, the unadapted and 393-update models classified 16 and 18 of 62 provisional DirtyInput targets correctly. Incorrect labels went from 21 to 26 and appropriate reviews on 21 insufficient controls went from 14 to seven. Synthetic development had three and four exact classifications among 24 cases, with seven and eight wrong labels. No new package was promoted. Cached selective-issue experiments found low-evidence native records with unsafe decisions at high margins.

The next fit continues from the verified step 393 weights on new training groups. It compares the same product with and without the correct leaf and explicitly supervises review for the latter. The optimizer is fresh because the objective changed.

## Matched abstention and natural training evidence

The continuation performed 279 updates on new groups and recorded 132 explicit matched abstention labels. Those weights lowered incorrect issues from 26 to 18 on the 62 provisional native targets but retained 11 exact classifications versus 18 for the first fit. Correct review was nine of 21, compared with seven of 21 for the first fit and 14 of 21 unadapted. The first fit's four synthetic exact classifications fell to zero of 24. The unadapted decision reproduced on every paired item. Retain the 138- and 279-update continuation artifacts for research.

Independently reviewed 77 blinded training-pool proposals across six current exports using the recorded proposal archive originating from 300,000 frozen training groups. Seventy had provisional exact references. Fifty-five proposals matched, 15 differed and seven cases remained unresolved. The highest observed route reached 17/19. A narrowly guarded catalog-sibling correction increased all-case agreement to 56/77. The training calibration and source classifications remain provisional. Golden and reserved native evaluation cases remain excluded from supervision.

A padded-backward probe reproduced the same logits on all 20 examples while increasing runtime at all tested batch widths. A separately tested compact localized prompt lowered median model time from 1.95 to 1.22 seconds in 131 matched calls. It sacrificed exact results on both development panels, so it remains an experiment. The next measured comparison isolates the extra review row in the compact options.

Removing the review row from the compact prompt recovered 15 of 62 provisional native exact classifications against 16 for the unadapted role reference. Incorrect issues increased from 21 to 27. Synthetic exact increased from three to five of 24, with ten incorrect issues versus seven. Keep the original prompt for the training comparison.

## Reviewed natural training pilot

Three blinded training audits reviewed 315 source groups. The second audit yielded 75 matching product families of 88 with a provisional family reference and 63 matching exact proposals of 77 with a provisional leaf. The third audit screened nominated families against the evaluation reservation before drawing 146 groups. It recorded 118 matching families of 141 and 112 matching exact proposals of 136. All proposals remained masked during the independent annotation. These rates measure proposal agreement on training candidates.

The expanded inventory retained 158 groups and 136 product families after the evaluation split checks, versus 34 groups and 31 families in the first inventory. An eight-option role search offers the exact leaf for 152 of the 158 groups. The signed inventory checks cover evaluation families, native group and evidence fingerprints, source snapshots, and the sealed catalog. The selected French export supplies 101 of the 152 candidates.

The [natural curriculum manifest](../../datasets/naturaldata/reviewed-dirtyinput-choice-v1.manifest.json) records 152 natural groups in 132 families and 1,507 audited synthetic groups. The raw, normalized text and blinded judgments are stored under the private local session artifact paths with recorded hashes. The pilot replaces every third scheduled synthetic example with a distinct, independently reviewed natural example. It keeps the seed, model revision, optimizer settings, LoRA geometry, shortlisted choice objective, and withholding cadence of the original 393-update fit. The natural pilot uses a fresh adapter. Compare the actual recorded checkpoints on exactly matching held-out development records before deciding whether to collect more natural examples or promote any candidate.

The bounded mixed recipe completed 356 optimizer updates in 888.873 seconds. The update trace confirms 118 different reviewed native groups, 238 synthetic groups, 86 withholding targets and 14 insufficient-evidence controls. The accelerator was Apple Metal and peak child RSS was 1.93 GB. The [step 356 manifest](../artifacts/eight-hour-reviewed-native-mix-v1-step-356/manifest.json) records the final checkpoint. The [mixed step 354](../artifacts/eight-hour-reviewed-native-mix-v1-step-354/manifest.json) and [synthetic step 354](../artifacts/eight-hour-role-shortlist-v1-step-354/manifest.json) permit comparison at the same update count. Evaluation keeps the eight independent role candidates fixed across the base model and both trained adapters.

The [matched checkpoint comparison](../configs/teacher-eight-hour-20261123-29.json) measured 137 development articles with all three model states. Unadapted LFM3 classified 16 of 62 provisional DirtyInput targets exactly and both step 354 fits classified the same 19 targets exactly. Incorrect native assignments were 21, 23 and 22 in the unadapted, synthetic and mixed arms. Appropriate review was 14, seven and nine of 21 native controls. Each arm scored three exact classifications out of 24 Golden Synthetic targets. The mixed fit reduced several unsupported assignments but introduced no new exact outcomes versus the matched synthetic fit.

The correct option was available for 41 of 62 native and nine of 24 synthetic exact targets. The [structured product-kind probe](../configs/teacher-eight-hour-20261123-30.json) changed 25 native candidate lists and added one exact option, a dust door. Golden Synthetic lists remained identical. The [description reranking experiment](../configs/teacher-eight-hour-20261123-31.json) added and removed one exact synthetic option and had zero net gains across the two development cohorts.

The [wider retrieval measurement](../configs/teacher-eight-hour-20261123-32.json) found 11 of the 21 missing native exact options and ten of 15 missing synthetic exact options in existing catalog search views. The remaining options were absent across the full measured set of views. The first four-option expansion comparison stopped on an experimental panel identifier error. The corrected run preserves the original options and evaluates three deterministic orderings of catalog family, sealed lexical and article-role candidates.

The [corrected expansion](../configs/teacher-eight-hour-20261123-34.json) increased native exact option availability from 41 to 45 of 62 and synthetic availability from nine to ten of 24. The original eight choices remained in their original positions. The next bounded experiment tests the same unadapted LFM3 on the extended options only when the original eight-option model issued a semantic review. Original issued results and pre-inference review guards are retained.

On [twelve-option review retries](../configs/teacher-eight-hour-20261123-35.json), the model selected the ninth position in all 64 newly issued outputs. Native exact increased from 16 to 17 of 62, wrong assignments increased from 21 to 40 and appropriate controls reviewed dropped from 14 to one of 21. Golden Synthetic exact stayed three of 24 with 19 wrong assignments versus seven. The median retry cost was 3.18 seconds across 76 additional calls. The [eight-option retry comparison](../configs/teacher-eight-hour-20261123-36.json) keeps the same extra candidates while retaining only the first four original options in the second pass.

The eight-option retry issued no new labels across 76 calls, including the four cases whose exact option was newly offered. Its end-to-end outcomes were identical to the reference. Median retry cost was 2.49 seconds. Both wider review policies remain experimental.

## Larger blind evaluation

The [second draw in this session](../configs/teacher-eight-hour-20261123-37.json) scanned the original 30,000 reserved keys, excluded all 363 previously reviewed raw groups, and selected 256 new groups from seven current exports. Independent inspection of normalized evidence and official catalog terminology assigned 168 provisional exact labels, nine insufficient-information controls and 79 unresolved outcomes before any inference.

The [review freeze](../configs/teacher-eight-hour-20261123-38.json) excluded a close variant of a previously reviewed core drilling kit. Grouping same-series apparel and locker cases left 255 records in 251 evaluation groups. Development has 179 articles in 175 groups with 119 exact references spanning 107 families. Forty exact families are new in the reviewed DirtyInput. Confirmation has 76 other groups with 48 exact references, 26 unresolved records and two controls. The private source snapshots and complete review are pinned by the versioned manifests. The older and new confirmation panels remain separate from model fitting and development inference.

Retrospective checks found no group or exact normalized evidence collisions with the earlier mixed training manifest. Twenty of the 119 new development targets and eight of the 48 confirmation targets belong to catalog families represented somewhere in the earlier mixed training inventory. Future experiments on the retained trained adapters must report this distinction when claiming generalization to previously unseen families.

The [first broader comparison](../configs/teacher-eight-hour-20261123-39.json) completed 179 paired real articles. The unmodified recommendation issued 26 correct and 33 wrong among 119 exact-reference articles. Independent role retrieval issued 25 correct and 35 wrong. Exact options available increased from 68 to 76 and matching families from 79 to 88. Group-weighted exact changed from 21.26% to 19.97%. Both methods reviewed five of seven insufficient-evidence controls and neither produced technical errors. Current candidate selection continues to use the previous release evidence.

The [route replay](../configs/teacher-eight-hour-20261123-40.json) measured that either previously observed decision was correct for 33 of 119 articles and either candidate list offered the exact leaf for 84. A two-list agreement guard would add two exact results on the new native set, add one incorrect result and remove one justified review. It gave no increase on the previous native set and caused one additional wrong synthetic result. The [focused comparison](../configs/teacher-eight-hour-20261123-41.json) offered only the two rival categories in both answer orders. The model chose the first position under both orders in 45 of 46 cases. Requiring both orders to support a replacement changed no outcome.
