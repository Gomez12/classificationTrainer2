# 0001 Versioned EZ-base catalog and constrained local ranking

Accepted for candidate v0.1.0-rc.1.

Normalize the four authoritative workbooks into one content-addressed snapshot. Full paths identify leaf classes and resolve all four IDs and descriptions from the published catalog. Treat supplied classification fields as unverified input and omit identifiable classification fields from evidence. Build a multilingual index from the snapshot at runtime.

The permitted LFM3-1.7B text model is pinned to its immutable upstream revision. Conditioning it on a deterministic shortlist reduces the choice space and prevents a model token from becoming a catalog ID. The runtime combines model option logits with a lexical prior, and can abstain based on an explicit option or score margin. Scores are not interpreted as probabilities. The experiment record preserves the exact-token, fuzzy, lexical v2, semantic and adapted counterparts.

The initial confirmation showed a quality and coverage trade-off. The candidate delays promotion pending independently verified representative data and input examples. The LoRA checkpoint is kept separately because the measured adapted candidate regressed on synthetic development.
