# Transfer from terms to sentences

With four distinct ambiguities embedded in sentences, both adapters used an accepted term on 11 of 24 requests and completed one of eleven pairs. The continuation scored four term matches and no complete pair with empty context. Gains on isolated terms therefore did not transfer to sentences in this check. The secondary regex tracks sense words, not complete sentence meaning.

## Decision

Use the remaining window for an independent test of an explicit sense-selection instruction. Hold the trained checkpoint and generation settings fixed and change only the system wording. Reject any gain attributable to translating the context instead of the source.
