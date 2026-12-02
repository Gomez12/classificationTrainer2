# Reverse-language selection review

Backtranslation agreement yielded 0.5845 character similarity versus 0.5834 for the reference, with the same literal-token failure. Review found mixed term changes, frequently still technically wrong. The added decode calls were not justified.

## Decision

Train a direct semantic-contrast arm from the expanded reference. Use twenty-four bilingual parallel variants in twelve groups with opposite negation, directions, materials, product types or units, plus a lighter replay of original supplier text. Keep the held-out original passages untouched. This tests whether the model preserves critical distinctions better than simple text exposure.
