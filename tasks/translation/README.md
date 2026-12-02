# Context-aware Translation

Place original files containing domain text or terminology in [input/DirtyInputData](input/DirtyInputData/). Monolingual documents are welcome. Keep source filenames and folders where they identify origin or language. Place reviewed translations or approved terms, if available, in [input/GoldenInputData](input/GoldenInputData/). Git ignores input files.

The task covers Dutch, French, English and German in every direction. The first session profiles the supplied files for suitable passages, terms and parallel examples. The model experiments are recorded below.

## Request example

```json
{
  "sourcelanguage": "nl",
  "targetlanguage": "en",
  "context": "Technical manual for a hand pallet truck.",
  "text": "Laat de vorken zakken voordat u de palletwagen verplaatst."
}
```

## Result example

```json
{
  "translation": "Lower the forks before moving the pallet truck."
}
```

See the [task specification](TASK_SPEC.md) for data preparation and evaluation.

## Teacher experiments

The first session compares the pinned base model and four LoRA curricula on CUDA. The task's [dashboard](deliverables/CurrentState/index.html) links to the session report and its results. The profiling and alignment programs run only during data preparation. Model evaluation and training consume the four translation fields and, during training, a target translation.

To rerun the initial development benchmark with the verified checkpoint and dependencies in the task's local `assets/` directory, run `tools/run-experiment baseline` from this directory. The model revision and file hashes are in [the model configuration](experiments/configs/lfm3-1.7b.json).

The second session compares technical prose, terminology hints, literal placeholders, compressed product titles and longer formatted passages. The previous expanded adapter remains the general experimental reference. The terminology continuation with the conditional copy prompt is a separate placeholder-focused candidate. The latest dashboard links to the evidence for each.

The full half-hour session added original-source and contrast training. Its [session report](deliverables/CurrentState/teacher-translation-full30-20261202.html) records matched meaning review on original supplier passages and isolated tests for context, literal placeholders and compact titles.
