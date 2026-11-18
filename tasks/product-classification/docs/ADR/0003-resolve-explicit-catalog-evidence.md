# Resolve explicit catalog evidence before semantic ranking

**Status** Experimental

LFM3 sometimes missed specialized product classes when supplier descriptions and catalog labels used different words. The shortlist also conflated catalog siblings that differ by one safety-grade suffix or one textile fiber.

The experimental runtime checks source evidence for an explicit footwear type and grade, garment type and fiber composition, or a specific maintenance function. Each resolver requires a unique compatible leaf in the pinned EZ-base catalog. The existing LFM3 ranker handles cases outside those conditions. Both paths use the same output schema and versioned catalog.

The new synthetic confirmation set was frozen before the experiments. On 29 eligible cases, the explicit-evidence policy produced 21 exact labels, compared with 8 for the existing candidate. Each classified 6 of 9 deliberately ambiguous cases as needing review. Two eligible hammer cases still received wrong labels. The paired results and the supplier broad-type audit are recorded in [the session report](../../deliverables/CurrentState/session-teacher-synthetic-20261118.html).

The separate experimental bundle includes the three measured resolvers and the previously verified supplier-streaming reader. Rebuild it with `tools/build_evidence_candidate.py`. Evaluate additional product families and weak-evidence cases with fresh Golden Synthetic Data and retain any independently verified real-product labels for a separate quality assessment.
