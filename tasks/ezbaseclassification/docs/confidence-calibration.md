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

The `confidenceProfile` property identifies the loaded profile, currently `ezbase-context-912-confidence-cpu-v3`. Results from the portable GGUF backend require calibration on scores from that backend.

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
