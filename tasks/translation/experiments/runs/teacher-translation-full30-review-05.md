# Abbreviated source continuation

The continuation completed 1,008 updates. On the original development panel, similarity declined to 0.5623 and literal-token failures increased to two. It continued to mistranslate abbreviated catalog objects and introduced word noise in several languages. Retain the checkpoint for analysis.

## Decision

Try source-side agreement as an experimental selection signal over the already measured greedy candidates. Reverse each candidate into the source language, gate overrides on matching identifiers and numeric tokens, and keep the established reference whenever the measured agreement is close. Do not use target references when selecting candidates.
