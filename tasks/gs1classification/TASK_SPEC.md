# Part B — Active Task Definition

## B1. Objective

Task ID `gs1classification`, version `0.1.0`.

Classify each identifiable trade item into a GS1 Global Product Classification (GPC) brick and populate evidence-backed GPC brick attributes and applicable GS1 trade item fields. Support an explicit GPC release and, for trade item enrichment, an explicit sector, target market, trade item context and versioned requirements profile.

## B2. Inputs and references

- Place supplier exports in `input/DirtyInputData/` and examples with expected results in `input/GoldenInputData/`. Retain original files, product and supplier identifiers, and source locators such as sheet and row, XML path, or page. Preserve GTINs as strings, including leading zeroes. Keep trade item and packaging levels distinct.
- Profile article and independent group counts, suppliers, languages, formats and ingestion gaps before choosing adapters or experiments. Treat existing annotations as hints until verified against the product evidence and applicable release.
- Use the versioned sources in [the reference inventory](references/README.md). Resolve the full GPC hierarchy (Segment, Family, Class, Brick) from the selected catalog. Prefer normative Oxford English definitions and consult both inclusion and exclusion criteria.
- Resolve trade item requirements from the applicable global, regional and local rules. Use the GPC-to-GDM mapping where applicable. Record the GPC, GDM and GDSN versions independently. For a GDSN profile, verify which GPC release the recipient supports. Select the initial sector and target market after reviewing the supplied data.

## B3. Result contract

Emit one result per parsed trade item and requested profile. Include `product_id`, `source_locator`, `gpc_release`, `status`, `brick_code`, `brick_attributes`, `trade_item_fields` and `issues`. Include `supplier_id` and `gtin` when available, and identify the selected `requirements_profile` for trade item validation. Include a source locator or evidence excerpt for every populated value.

- Use `classified`, `abstained`, or `error` for brick classification. Use a null brick and empty brick attributes when classification fails. Report unreadable files and records without a usable ID in source-level diagnostics.
- For each populated brick attribute, return the attribute code and its permitted value code for that brick and release. Validate both against the catalog.
- For each populated trade item field, return the BMS ID where defined, the technical path, and the typed value with any applicable unit, language or code list. Preserve repeated values and the packaging level they apply to. Evaluate mandatory and conditionally mandatory fields against the applicable rules, including cross-field dependencies and cardinality. Retain the rule ID where available.
- Report missing required evidence, unresolved applicability, conflicting evidence and invalid values as distinct issues. Use `passed`, `incomplete`, `failed`, or `not_evaluated` as a separate trade item validation status. A profile with unevaluated rules cannot pass. Do not infer GTINs, measurements, claims or regulated information from the brick alone.

## B4. Training and evaluation

- Keep product variants, translations and related packaging records in the same dataset split. Build synthetic and verified coverage across independent product groups, GPC families, sources, languages, formats and applicable profiles. Include hard neighboring bricks and examples where conditional requirements do and do not apply.
- Score exact brick accuracy by group, counting eligible abstentions as misses. Measure evidence-backed attribute and field precision and recall end to end and conditional on a correct brick. Track ingestion coverage, invalid outputs and missing mandatory fields separately.
- Compare baseline and challenger on matched development cases. Confirm changes on frozen held-out cases before making improvement or release claims.
