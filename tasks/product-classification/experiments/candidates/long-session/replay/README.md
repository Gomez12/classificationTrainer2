# Teacher session source snapshots

These patches recover intermediate worker versions that were used between Git
commits in session `teacher-review-20261118`. Each recovered file matches its
recorded SHA-256 in the run configuration.

| Runs | Base commit | Patch | Scope |
| --- | --- | --- | --- |
| 5–6 | `8366338` | `run-05.patch` | Neutral option scoring worker |
| 9 | `90cf0f7` | `run-09.patch` | Measurement worker |
| 10 | `3296688` | `run-10.patch` | Search and measurement workers |
| 11 | `3296688` | `run-11.patch` | Search and measurement workers |

In a separate checkout of the base commit, apply the archive patch with
`git apply --unidiff-zero`. Verify the recovered source against the corresponding
configuration in `experiments/configs/` before using it. Run 9's exact search
worker is unverified. Runs 1–3 did not record implementation hashes.
