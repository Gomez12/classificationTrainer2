# EZ-base confidence in the CPU preview

`Confidence` estimates the probability that the issued level-4 catalog path is exact for the supplied article. Each issued probability is a number between zero and one, rounded to four decimal places. Results that require review or report an input or inference error carry `null`.

The CLI calculates the probability after the article decision. Its inputs come from the existing model scores and catalog evidence for the selected path. The probability calculation uses the same forward pass as classification.

The calibration profile is tied to the Context 912 adapter, the catalog snapshot, the shortlist, the prompt and the PyTorch CPU environment that produced its input scores. The CLI verifies the profile and its recorded fingerprints at startup. A preview with an incompatible profile emits `null`.

## Try the existing WebTest

From the repository root, run the local WebTest with the prepared Python environment and local model artifacts.

```sh
bun tasks/ezbaseclassification/deliverables/WebTest/server.ts
```

The JSON view shows `Classification[0].Confidence` for both the single article form and file uploads. [Open the local WebTest](http://127.0.0.1:3939)

```sh
.venv/bin/python tasks/ezbaseclassification/deliverables/Cliscript/classify.py --preview-info
```

The `confidenceProfile` property identifies the loaded profile, currently `ezbase-context-912-confidence-cpu-v3-input3-role1`. This revision uses the v3 probability coefficients and verifies the supplier reader and sold-subject review policy used by the CLI. Results from the portable GGUF backend require calibration on scores from that backend.

## Supplier file uploads

The local CPU preview recognizes BMEcat XML, manufacturer CSV exports and manufacturer workbook sheets alongside the ordinary file layouts. Workbook routing operates by sheet, so a standard SKU tab and a supplier tab can coexist. The WebTest passes XML, CSV and XLSX files through the normal CLI.

For DATANORM `.001` and legacy Excel `.xls` files, use the CLI with a file path. Legacy Excel requires `xlrd==2.0.2` in the preview environment.

```sh
.venv/bin/python tasks/ezbaseclassification/deliverables/Cliscript/classify.py --input path/to/supplier.001
```

The CLI reader audit matched the existing supplier inventory on 595,196 identified rows and 558,359 mapped names or descriptions across 87 download files. These counts include repeated articles across exports. The model can return a review result when the supplied article lacks sufficient evidence for an exact EZ-base class.

The XLSX reader recognizes the assortment-change layout by its order number, successor, status, GTIN and price columns. A row containing only manufacturer metadata and one compact mixed letter-and-digit model code returns `insufficient_information` with null confidence before model inference. A full comparison verified that it preserved the article identities for all 36,837 rows in the change workbook, referred 25,515 compact-code rows and preserved the evidence on the other 11,322. The rule referred all 20 known wrong classifications on a separate 24-article confirmation. Their previous confidence values were below 0.011. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

The two observed ABB DATANORM exports split some words at a fixed character boundary. On 24 new articles with paired BMEcat reference descriptions, a candidate repair yielded ten known incorrect classifications, matching the current reader's count. Two errors moved to review and two reviews became incorrect classifications. The original DATANORM parsing remains selected. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## Measurements

The selected profile was fitted to 397 issued decisions from four calibration training cohorts. Each observation came from the same Context 912 decision path used in the preview. The fit uses score margins and support in the product text for the selected catalog path. Group and supplier folds determined the feature set and regularization. An exploratory fit used evidence with an earlier protected designation and was discarded before the operational profiles were fitted.

The runtime recovers recognizable product fields when a single pasted description contains supplier metadata. Brand, model codes and similar fields are kept out of the descriptive confidence features. The recovered field view is used only after classification. The initial confidence computation on 37 issued real paste views was the development comparison that motivated this recovery.

The following comparisons use identical decisions and ground truth in each row. Brier score is mean squared probability error. Lower values indicate better probability estimates.

| Evaluation panel | Input articles | Issued paths | Exact paths | Raw choice Brier | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| New protected synthetic form descriptions | 80 | 52 | 37 | 0.2572 | 0.0138 |
| Separate reviewed original supplier files | 109 | 101 | 95 | 0.0531 | 0.0452 |
| New protected broad synthetic files | 128 | 81 | 75 | 0.0713 | 0.0607 |
| Difficult original supplier evidence | 35 | 28 | 5 | 0.7719 | 0.3520 |
| Independent actual supplier text pasted in the form | 47 | 33 | 17 | 0.4386 | 0.1492 |
| Complete-text portion of the independent paste panel | 35 | 24 | 12 | 0.4553 | 0.1576 |
| Clipped-text portion of the independent paste panel | 12 | 9 | 5 | 0.3938 | 0.1267 |

At confidence of at least 0.9, 65 of 65 broad synthetic and 72 of 73 original supplier-file decisions were exact. Four of five independent supplier pastes and four of eight difficult original supplier decisions above that cutoff were exact. The panels differ in how often they contain ambiguous or incomplete articles, and these results support cohort-specific interpretation.

The standard CLI and WebTest produced identical results in the single article form and the JSON and XML uploads. A replay of 507 matched cases in 430 distinct groups changed only the `Confidence` field. All 371 issued paths received numeric confidence and all 136 review results retained `null`.

The hard original-file panel concentrates on spare parts and incomplete product context. Its mean probability was 0.654 and its exact rate was 0.179. The CLI's existing normalizer keeps up to 480 characters per input text field. The clipped-text evaluation has only nine issued decisions and an earlier ten-decision diagnostic showed substantial underconfidence. These scopes need stronger evidence and calibration before production use.

The profile uses the last verified official catalog snapshot, `ezbase-574510655b86489b2bfb`. The publisher hostname could not be resolved for a fresh download during the session. [Confidence session report](../deliverables/CurrentState/session-teacher-confidence-2h-20261128.html)

## Additional supplier-file evaluation

The active CPU preview was measured on 98 additional source articles from 14 files in nine formats. The labels were verified against the source evidence and current catalog before the first model call. The menu offered 60 of 61 verified exact paths. The classifier returned 49 exact paths and correctly referred 14 of 37 review controls. All 80 issued classifications included a probability.

On these issued decisions the CPU profile reduced Brier score from 0.3628 for raw choice softmax to 0.1919. The average forecast was 0.7695 while 49 of 80 decisions were exact. Before applying the role review policy, twelve wrong choices had confidence of at least 0.8, including a printed radio pictogram classified as a radio and a washing-machine drain trap classified as the complete appliance. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## Review when the product is a part or a printed label

The active CPU preview asks for review when the chosen catalog class describes a referenced object and the evidence explicitly says that the article supplies a separate part or marker. For example, a laptop sleeve needs a different class from the laptop it protects. Such a review has reason `contradictory_product_context` and confidence `null`. The policy uses the existing model choice and does not run the model again.

On 50 independent French source articles with preregistered role constraints, the policy referred eight of ten known wrong references and kept all five verified exact choices. On 100 controlled Dutch, English, French and German articles in 36 protected families, it referred all 51 known wrong references and kept all 30 issued exact choices. The integrated CLI preserved all 307 verified exact decisions across 678 paired cases and produced 71 explicit role referrals. These results are specific to the tested source and contrast panels. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

A separate set of 27 downloaded articles in BMEcat, XLSX, XLS and CSV tested catalog applicability. The preview selected 13 of 14 verified exact paths, with the remaining path absent from the shortlist. It issued ten paths that the source evidence ruled out, including eight forecasts of at least 0.8. One other issued path remains unadjudicated. Showing the complete top-level departments on each option preserved the same 13 exact choices and produced nine known wrong paths. The magnitude of the score shifts overlapped between correct and wrong choices. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

Two original ifm BMEcat exports shared 10,665 article IDs in German and English. On 32 separately checked pairs, each language issued two of four verified exact paths and seven known wrong paths. Only five pairs issued the same path, with a median absolute confidence difference of 0.1577. The same verified pressure-sensor path received 0.2448 in German and 0.4284 in English. The localized source views differ in wording and some product detail. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## Broad protected confirmation

The active CPU preview was tested on 192 new catalog-shaped inputs in 192 protected families across 29 departments. Four languages and four supplier layouts contributed 48 inputs each. It identified 121 of 144 verified exact paths, or 84.0%, and correctly referred all 48 unspecified-variant controls. All 144 exact targets were on the shortlist. Six of the 16 eligible reviews had the correct option at the top of the raw model scores.

All 128 issued decisions carried reproducible numeric confidence. Of those, 94.5% were exact and mean confidence was 0.8321. On these decisions, calibrated Brier was 0.0920 and raw choice Brier was 0.0570. The group-bootstrap interval for the paired difference was −0.0216 to 0.0902. The verified source panels above provide a separate measure of transfer to original supplier articles. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

The 11 exact outcomes with confidence below 0.2 had a generic title and an explicitly supplied, qualified variant. A separate experiment cleared the conflict feature only when the supplied variant extended the generic title and the full assortment resolved to the same issued path. This reduced Brier from 0.0920 to 0.0291 on the 128 discovery outputs and raised five exact forecasts on two earlier protected subsets. All 20 known incompatible title controls retained their conflict. A scan of 896,095 normalized supplier rows found no example meeting the required source field condition. The projection remains experimental. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## Experimental Q8 calibration

The Q8_0 measurements use the Context 912 weights with the local arm64 llama.cpp CPU engine. The experimental fit uses 448 issued outcomes from 582 calibration articles. The fit and decision threshold were fixed before scoring the separate 196 input articles.

| Independent Q8 evaluation panel | Input articles | Issued paths | Exact paths | Raw choice Brier | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real supplier articles with difficult evidence | 42 | 25 | 13 | 0.4366 | 0.1574 |
| Shared-caption synthetic articles | 56 | 45 | 17 | 0.5489 | 0.2160 |
| Additional real supplier articles | 98 | 81 | 52 | 0.3355 | 0.1748 |
| Combined | 196 | 151 | 82 | 0.4159 | 0.1842 |

The proposed 0.35 threshold would retain 81 of 82 exact classifications and refer 20 of 69 wrong choices for review. Seven wrong choices still reached at least 0.8 after calibration. On the 146 identical decisions available in both engines, the signed CPU formula applied to Q8 logits had a median absolute shift of 0.0091. The targeted synthetic panel accounted for most of the dedicated Q8 fit's measured gain over that projection. The Windows x64 build requires its own runtime measurements. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## GGUF precision on macOS

On the 98 additional supplier articles, F16 reproduced all CPU Float32 classifications and review decisions. On the 80 issued paths, evaluating the CPU formula on the F16 scores changed confidence by a median of 0.0001 and a maximum of 0.0004. The median model call was 3.53 seconds for F16, 3.65 seconds for Float32 and 4.94 seconds for Q8_0. The F16 weights occupy 3.47 GB and the Q8_0 weights occupy 1.85 GB.

On a separate 24-article panel selected for score divergences, F16 matched 24 Float32 decisions, Q8_0 matched 23, and Q6_K matched 20. That diagnostic deliberately concentrates difficult articles. The shipped Q4 representation also issued fewer exact decisions on both tested supplier panels. The comparisons used the same article and candidate menus on macOS arm64. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)

## Experimental suggestions for ambiguous products

A separate calibration experiment estimates the probability that the exact outcome is offered, then distributes that probability over the ordered shortlist. It uses the current model scores and shortlist and requires no new model forward.

The frozen evaluation contains 82 `ambiguous_product` decisions, with 35 verified exact targets. The first five retrieval candidates contained 33 of those targets. Ranking the same options by raw choice scores contained 30. The remaining two targets were missing from the original eight options. The experimental candidate probabilities improved aggregate multiclass Brier score from 1.212 to 0.505, but the catalog-shaped subset received probabilities that were too low. Candidate suggestions remain experimental and the WebTest shows the current CLI output schema. [Six-hour session report](../deliverables/CurrentState/session-teacher-confidence-6h-20261129.html)
