# PART B — ACTIVE TASK DEFINITION

**This part contains the task-specific requirements.**

For a future assignment, replace or modify PART B while retaining PART A.

Do not modify the global model allowlist through a Task Definition.

The Teacher must persist this specification as the active task's `TASK_SPEC.md`.

---

# B1. Task Identity

**Task ID:** `ezbaseclassification`  
**Task name:** ezbaseclassification  
**Task version:** `1.3.0`\
**Initial target classification:** EZ-base  
**Initial target language:** `nl-NL`

## Objective

Develop an AgentTrained capable of analyzing unknown or partially unstructured product information and assigning the most appropriate valid classification from a requested classification system.

The primary goal is broad good reliable classification quality, with maximum reliability and efficiency as secondary goals.

These changes should be handled through versioned Task Definition updates.

---

# B2. Input Requirements

The input consists of product/article information with an unknown structure.
Input may be structured, semi-structured, or relatively unstructured.
Every valid product record is expected to contain an identifiable equivalent of a `ProductId`.
The identifier may have an unexpected field name or representation.
A `SupplierId` may or may not be available.
The system must not assume that product data uses a fixed field structure.

## Input Directories

### DirtyInputData

`tasks/ezbaseclassification/input/DirtyInputData/`

Contains realistic examples representing the input formats the runtime must support.

All supplied examples must be inspected.

Some examples may appear to contain completed classifications, but these must not automatically be treated as verified correct labels.

The Teacher should use these files to identify required ingestion capabilities.

Every supported file in this directory must be processable by AgentTrained.

Processing means that the runtime can read the file, identify relevant records, and return a classification result or an explicit reason why classification was not possible.
Reading files and identifying relevant records is something that can be best expressed in deterministic program files, while returning a classification result should probable be mostly done with training the model, as it is just a really broad input set.

It does not mean that every article must receive a classification.

It is the Teachers job to create synthetic golden data examples for this kind of input. This synthetic data must be broad and representative of the dirtyinput data so the training does not go into a small focussed niche where it can't come out of.

### GoldenInputData

`tasks/ezbaseclassification/input/GoldenInputData/`

Contains examples that are expected to include, or reliably imply, correct classification outcomes.

The Teacher may transform verified examples into golden evaluation records.

Uncertain ground truth must be flagged rather than assumed correct.

## Input Processing

The runtime must be able to:

1. Detect supported input formats.
2. Read files and archives safely.
3. Identify individual product records.
4. Extract product identifiers.
5. Extract relevant product information.
6. Normalize the information for semantic classification.
7. Process multiple products within a single file.
8. Preserve traceability to the original source.
9. Report errors and unsupported records.

The Teacher may implement deterministic file parsers, normalization routines, and adapters.

These components should be separated from the semantic classification model.

The runtime must not assume a fixed number of attributes or fixed product description structure.

The Teacher must investigate the actual examples before deciding which input adapters are necessary.

---

# B3. Multilingual Requirements

The system should detect the input language as accurately as possible.

Language identifiers must follow **BCP 47 / IETF Language Tag** conventions.

Use `und` when a language cannot reliably be determined.

Distinguish between:

- Input language.
- Requested classification description language.
- Available catalog languages.

The initial MVP prioritizes Dutch product information and `nl-NL` descriptions.

The architecture must support multilingual expansion.

When a requested description language is unavailable, the runtime must follow a documented fallback policy or explicitly report its unavailability.

The runtime must not invent official classification descriptions or translations.

---

# B4. EZ-base Classification Sources

The Teacher must download and process the following classification files:

**Dutch**

https://file.ez-base.nl/Reports/Classification/EZ-baseClassificationNL.xlsx

**German**

https://file.ez-base.nl/Reports/Classification/EZ-baseClassificationDE.xlsx

**English**

https://file.ez-base.nl/Reports/Classification/EZ-baseClassificationEN.xlsx

**French**

https://file.ez-base.nl/Reports/Classification/EZ-baseClassificationFR.xlsx

## Classification Normalization

The Teacher must transform these files into a standardized, versioned classification catalog.

The catalog must include:

- Classification IDs.
- Hierarchical relationships.
- Classification descriptions.
- Available description languages.
- Source metadata.
- Validation results.
- Version identifiers.

The Teacher must verify that the different language files represent compatible classification structures.

Conflicts, missing translations, or inconsistent hierarchies must be documented.

## Catalog Independence

The classification catalog must remain logically separate from the trained model.

The Teacher downloads, interprets, normalizes, and versions the external classification.

AgentTrained must not download or parse the original Excel classification files during normal inference.

Instead, it receives a published catalog snapshot suitable for runtime use.

## Classification Updates

The Teacher must check for changes in the source classification at the beginning of each training session.

The Teacher must determine whether detected changes require:

- Catalog regeneration.
- Retrieval-index updates.
- Instruction updates.
- Additional training.
- Additional evaluation.
- A new release.

A catalog update must not automatically overwrite the stable runtime catalog.

Old catalog versions must remain available for reproducibility and rollback.

---

# B5. Classification Architecture

The Teacher has freedom to determine the most effective architecture.

Possible components include:

1. Input ingestion.
2. Product normalization.
3. Classification candidate retrieval.
4. Semantic classification using the selected small model.
5. Confidence assessment.
6. Classification validation.
7. Structured JSON serialization.

The Teacher should investigate whether candidate retrieval improves accuracy or efficiency.

Potential methods include:

- Lexical retrieval.
- Semantic similarity using permitted models.
- Hierarchical candidate filtering.
- Candidate reranking.
- Direct classification.
- Hybrid retrieval and classification.

No method is mandatory unless required for correctness.

The Teacher must experimentally determine which combination performs best and keep notes on what did and didn't work so we don't retry earlier failed attempts.


## Classification Validity

Every returned classification must exist in the active EZ-base catalog.

The classification hierarchy must be internally consistent.

Classification descriptions must match the selected IDs and requested language.

The runtime must not fabricate classification identifiers.

---

# B6. Explicit Non-Classification

**AgentTrained is explicitly allowed to decide not to classify a product.**

This is an intentional functional requirement.

The system must distinguish between:

- A valid, sufficiently supported classification.
- An ambiguous product.
- Insufficient product information.
- Invalid product input.
- Technical execution errors.

When classification evidence is insufficient, use a `needs_review` outcome.

The runtime must not force the small model to guess simply to maximize classification coverage.

However, the Teacher must measure how abstention affects overall usefulness.

An agent that refuses to classify almost everything must not be considered successful merely because its few classifications are accurate.

Both correctness and coverage matter.

The Teacher should investigate confidence calibration and appropriate decision thresholds.

Do not report arbitrary language-model confidence values as statistically calibrated probabilities.

---

# B7. Output Requirements

AgentTrained must produce valid structured JSON.

The output must preserve the original product identity and allow future support for additional classification systems.

## Proposed MVP Output

The following illustrates the required structure using non-real placeholder classification identifiers:

```json
{
  "SchemaVersion": "1.0.0",
  "SupplierId": "Supplier-Id",
  "ProductId": "EXAMPLE-001",
  "Classification": [
    {
      "ClassificationSystem": "EZ-base",
      "ClassificationVersion": "catalog-version",
      "ModelVersion": "model-version",
      "Status": "classified",
      "Confidence": 0.98,
      "EzBaseClassification": {
        "DescriptionLanguage": "nl-NL",
        "Classification1Description": "Example level 1",
        "Classification1Id": "EXAMPLE-L1",
        "Classification2Description": "Example level 2",
        "Classification2Id": "EXAMPLE-L2",
        "Classification3Description": "Example level 3",
        "Classification3Id": "EXAMPLE-L3",
        "Classification4Description": "Example level 4",
        "Classification4Id": "EXAMPLE-L4"
      }
    }
  ]
}
```

All placeholder classification identifiers above are illustrative only.

Actual output must use real, valid catalog identifiers.

## Required Fields

- `SchemaVersion`
- `SupplierId`
- `ProductId`
- `Classification`

Each classification entry must identify:

- Classification system.
- Classification version.
- Model version.
- Status.
- Confidence.
- System-specific classification details.

## Allowed Status Values

At minimum:

- `classified`
- `needs_review`
- `invalid_input`
- `error`

When classification does not succeed, the system-specific classification payload may be null.

Include a structured reason for non-classification.

When source identity is unavailable because extraction failed, `ProductId` may be null in an error result.

## Ambiguous EZ-base Review Suggestions

When an EZ-base result has `Status: "needs_review"` and `Reason.Code: "ambiguous_product"`, place the `ClassificationPossibilties` array at product level alongside `Classification`. This spelling is part of the JSON contract. The primary classification entry records the review outcome with null `Confidence` and null `EzBaseClassification`. All other outcomes use the ordinary result format.

The array contains up to ten distinct valid level-4 catalog paths in descending model-score order. Each array item has a `Classification` object containing `ClassificationSystem`, `ClassificationVersion`, `ModelVersion`, `Confidence`, `ConfidenceMethod`, and `EzBaseClassification`. The latter contains the description language and the IDs and descriptions for all four levels. Return the available options when the valid shortlist contains fewer than ten.

Use the ordinary classification decision to determine whether suggestions are needed. Scoring a wider shortlist supplies review suggestions while the primary outcome stays a review. Reuse the original scored shortlist if the wider pass fails.

## Confidence

For an issued classification, `Confidence` is a validated value from 0 to 1 when calibration is available.

For a review suggestion, `Confidence` is a relative model score from 0 to 1. Set `ConfidenceMethod` to `shortlist_softmax` and normalize the scores over the scored candidates and the abstention option. Only catalog paths appear in the array. Treat suggestion scores as relative ranking evidence for manual review.

## Formal Schema

The Teacher must implement and maintain a formal JSON Schema defining:

- Required fields.
- Optional fields.
- Nullability.
- Supported statuses.
- Classification payload structures.
- Error handling.
- Compatibility/versioning rules.

The runtime must validate all output against this schema.

The JSON Schema must be included in the deployed AgentTrained artifacts.

The [review possibilities extension](deliverables/agenttrained/schemas/review-possibilities.schema.json) augments the base result schema. `SchemaVersion` remains `1.0.0` for this additive extension. Readers can continue to validate archived results without suggestions.

## Future Classification Systems

The outer output structure must remain reusable.

A future classification system may provide its own payload instead of `EzBaseClassification`.

Avoid requiring changes to generic output handling when new classification systems are added.

---

# B8. Task-Specific Evaluation

The primary objective is **broad reliable classification quality on representative unseen products**.

## Primary Metrics

### Level-4 Exact Match

Measure the percentage of issued level-4 classifications that exactly match verified ground truth.

### Coverage

Measure the percentage of eligible products that receive a classification rather than an abstention.

### Overall Correct Classification Rate

Measure the percentage of all eligible products receiving the correct classification.

This must include the effect of abstentions on overall coverage.

## Secondary Metrics

### Hierarchical Accuracy

Measure correctness at each classification level.

### Invalid Classification Rate

Measure predictions referencing nonexistent or inconsistent catalog identifiers.

The target is zero invalid classifications.

### JSON Schema Validity

All successful runtime outputs must conform to the documented schema.

### Input Processing Success

All supported DirtyInputData examples must pass the ingestion pipeline without silently losing records.

### Abstention Quality

Measure whether the system appropriately abstains on insufficient or ambiguous input.

For ambiguous EZ-base results, verify the suggestion array, ranked order, score bounds and valid catalog paths. On a labeled panel, report how often the verified path appears among the suggestions together with the eligible count. Use the primary `Classification` entry for issued accuracy and coverage.

### Inference Performance

Measure:

- Latency.
- Throughput.
- Memory usage.
- Relevant compute costs.

## Evaluation Breakdowns

Where enough data exists, evaluate by:

- Product category.
- Input format.
- Input language.
- Supplier.
- Description completeness.
- Classification depth.

Always show the number of evaluated records alongside percentages.

## Model Selection

Prioritize:

1. Validity and correctness.
2. Classification quality.
3. Useful coverage.
4. Robust processing of realistic input.
5. Inference efficiency.
6. Portability.

Do not sacrifice a substantial amount of classification quality merely to obtain marginal speed improvements.

Preserve Pareto-optimal candidates when they offer different useful trade-offs.

### Teacher Training Reference

Use protected, catalog-verified Golden Synthetic examples as the primary benchmark for selecting the checkpoint that guides further training. Compare the current reference and each candidate on the same frozen examples with held-out product families. Evaluate exact level-4 matches together with incorrect classifications, coverage, and appropriate review.

Continue broadening training and evaluating checkpoints even when independently verified supplier records are unavailable or insufficient. Expand Golden Synthetic around the observed DirtyInput formats, languages, and underrepresented product families while keeping its evaluation examples protected from training.

Use supplier annotations and model disagreements to investigate errors and prioritize coverage gaps. Separately verified real examples supplement the benchmark as they become available. Apply the task's release criteria when publishing a stable release.

---

# B9. Synthetic Data Strategy

The Teacher must generate relevant synthetic training data for product classification.

The examples should represent realistic products and variations.

Important aspects include:

- Different product categories.
- Similar-looking products with different classifications.
- Technical terminology.
- Different languages.
- Supplier-specific terminology.
- Incomplete product descriptions.
- Abbreviations.
- Spelling variations.
- Noisy structured data.
- Ambiguous products.
- Difficult classification boundaries.

Synthetic examples must reference actual valid catalog categories.

Do not fabricate nonexistent classifications for ordinary positive training labels.

The Teacher should emphasize useful diversity rather than unnecessarily large datasets.

Synthetic data must not duplicate or closely reproduce protected golden evaluation records.

The actual supplied DirtyInputData examples are especially important when determining realistic input distributions.

The teacher should generate synthetic data in amounts appropriate to the DirtyInputData because the input directory define the broadness of the task, so don't produce 200 synthetic products in there are 1 million input records, aim for at least 10% to start as the teacher.
---

# B10. AgentTrained Deliverables

The task-specific deployable output must be written under:

`tasks/ezbaseclassification/deliverables/agenttrained/`

It must include:

- The selected permitted small model or an immutable model reference.
- Any trained adapters or checkpoints.
- Tokenizer and model configuration.
- Optimized task instructions.
- Classification runtime.
- Normalized EZ-base catalog snapshot.
- Any required candidate indexes.
- JSON Schema.
- Dependencies.
- Release manifest.
- Installation and execution instructions.
- Reproducible functional tests.

The instruction set and the model are separate, important deliverables.

The model must not simply be replaced by a reference to the large Teacher Agent.

The runtime must be able to perform inference without invoking the Teacher.

## Pi-agent Integration

Provide an operational Pi-agent integration under:

`deliverables/Cliscript/`

The implementation must be suitable for testing through the Pi-agent TUI when the corresponding environment is installed and available.

It should allow a user to submit input data, perform classification, and inspect the JSON result.

## Other Agents

Provide a generic interface that Hermes, Codex, and other compatible agents can invoke.

Do not hardcode product-classification logic into the generic Teacher Framework.

Host-specific integration code should remain modular.

---

# B11. MVP Completion Criteria

The initial product-classification MVP is considered functionally complete when:

1. The project has a working Teacher Framework and independent Task Definition.
2. The Git repository is initialized and appropriately versioned.
3. The global model allowlist exists and is respected.
4. The EZ-base sources have been normalized into a versioned catalog.
5. The required input examples can be processed.
6. The system extracts individual products and their identifiers.
7. The small model produces semantic product classification.
8. The system returns only valid catalog identifiers.
9. Explicit non-classification is supported.
10. Output follows a validated JSON Schema.
11. A reproducible baseline and evaluation process exist.
12. At least one real optimization experiment is documented.
13. A task-adapted model checkpoint is produced when training resources permit.
14. A functioning independent AgentTrained runtime exists.
15. The Pi-agent integration has been implemented and tested where its execution environment is available.
16. The HTML dashboard is available.
17. The first session report is available.
18. Experiment and release versions are recorded.
19. The task can be resumed by a new Teacher instance without previous conversation history.
20. Existing stable releases remain recoverable.

When verified evaluation data are insufficient, clearly state that classification accuracy is not yet established.

When training or integration is technically blocked, record the exact limitation and mark the affected criterion incomplete rather than falsely reporting success.

# Notes
Please do note that the processing of input files is a perfectly mostly deterministic task, handling zip-files and xlsx files etc is a perfectly deterministic task.
But the classification task is because of its size and width and breadth probably mostly a thing that should be handled by training the model, as in the end we are talking about millions of products over a lot of classifications
