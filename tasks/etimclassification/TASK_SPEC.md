# Part B — Active Task Definition

## B1. Objective

Task ID `etimclassification`, version `0.1.0`.

Train a model on examples spanning multiple ETIM releases. For each product ID, predict an ETIM class and populate evidence-backed features for the explicitly requested target release. Select initial releases, languages, and input adapters after profiling the supplied files.

## B2. Inputs and references

Use `input/DirtyInputData/` for representative supplier exports and `input/GoldenInputData/` for reviewable expected classes and feature values. Preserve product IDs as strings, including leading zeroes, and retain supplier identity and source locators where available. Profile record and product group counts, languages, formats, release coverage, and ingestion gaps before selecting the first experiment. Keep parsing and normalization separate from model inference.

Store official ETIM catalogs in `references/raw/<release>/`. Record the release, source, checksum, languages, and measurement system of each snapshot. Identify the source annotation release independently of the target release. Verify supplier annotations against the applicable catalog and product evidence before using them as ground truth.

## B3. Result contract

Emit one result per parsed product and requested release. Include `product_id`, `etim_version`, `class_id`, `features`, `status`, and a source locator. Include the supplier ID when available. Use `classified`, `abstained`, or `error` as the status. An abstention or error carries a reason, a null class, and an empty feature list. Report records with unrecoverable IDs in source-level diagnostics. Report unsupported target releases explicitly.

Return an ETIM class code and one entry per populated feature. Each entry includes the feature code, the typed value, and a unit code when specified by the catalog. Use a permitted value code for alphanumeric features, a Boolean for logical features, a number for numeric features, and an ordered minimum and maximum for ranges. [ETIM model definition](https://www.etim-international.com/classification/model-information/)

Validate class membership, feature applicability, permitted values, types, and units against the exact target snapshot. Populate features supported by product evidence. Report unavailable or ambiguous values separately from populated features.

## B4. Training and evaluation

- Keep translations, related articles, and the same product annotated against different releases in the same dataset split.
- Build development coverage across independent product groups, suppliers, languages, formats, and releases. Include cases whose class or feature definitions change across releases.
- Train on release-labeled examples. Measure exact class accuracy by target release, counting eligible abstentions as misses. Measure feature precision and recall against verified labels both end to end and conditional on the correct class. Track catalog validity and ingestion coverage separately.
- Compare baseline and challenger on matched cases and use frozen confirmation for improvement claims and release decisions. Keep protected data outside Git.
