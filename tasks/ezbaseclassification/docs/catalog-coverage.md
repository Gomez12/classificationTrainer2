# Full EZ-base catalog coverage

The coverage archive has two parsed Golden Synthetic records for every one of the 25,934 catalog leaves. The original Dutch, French, English and German descriptions determine the expected IDs. Official punctuation is part of the label evidence. It distinguishes paths such as SKG-rated lock cylinders whose word-only signatures coincide.

The Teacher inspected 300,085 sampled groups across the nine DirtyInput exports. The scan found usable captions and locales in 46,299 groups, spanning 5,209 leaves across 2,159 catalog families. The source manifests and catalog snapshot identify the input revisions.

| Basis for a synthetic record | Golden Synthetic records | Interpretation |
| --- | ---: | --- |
| Direct category | 10,418 | A sampled group supplied a unique catalog caption and a usable language. |
| Observed family | 25,650 | A related category in the same level-3 family supplied a format and language profile. |
| Observed format only | 15,800 | The catalog supplied the categories and an actual export supplied the file layout. |

The scope scan retains aggregate counts and format descriptors. The generated archives contain synthetic product identities and official catalog wording. The German input has one directly supported fixture. Most cases follow the Dutch and French exports.

The [Golden Synthetic manifest](../datasets/checkdata/goldensynthetic/all-catalog-golden-coverage-v2.manifest.json) points to the authored fixtures and the normalized outputs. Both files are local compressed JSONL with recorded content hashes. The [training manifest](../datasets/syntheticdata/dirtyinput-grounded-training-catalog-expanded-v1.manifest.json) points to the expanded corpus, inherited shards and new shard. The established [family and alias exclusions](../datasets/checkdata/million-training-exclusions-v1.manifest.json) apply to the expanded training set. The full catalog coverage archive uses its own templates and is reserved for evaluation use.

The full-catalog archive specifies expected outputs for inputs with catalog hierarchy cues. Use the established source-grounded and protected confirmation panels to measure classification quality. For independent family-level evaluation using any part of the catalog coverage archive, establish the checkpoint's training exposure first and hold out matching families, aliases and related products from fitting.

The [session report](../deliverables/CurrentState/session-teacher-all-categories-20261123.html) records the builds, the symbol-preservation correction and the final audit. The run configurations under `experiments/configs/teacher-all-categories-20261123-*.json` pin the input and implementation hashes. Recreate the artifacts in a fresh Teacher session with the same catalog, source pools, readers and preceding training archives.
