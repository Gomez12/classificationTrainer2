# Golden synthetic translation panels

- `technical-v1.tsv` contains four development groups and six frozen confirmation groups. Every group supplies all twelve directed translation requests.
- `prose-v1.tsv` contains four frozen two-sentence groups, also covering all twelve directions.
- `context-v1.tsv` uses four ambiguous source terms, with two meanings per term and all three target languages. Each row lists acceptable translations separated by pipes. Context-pair correctness requires both meanings to match their corresponding allowed translation sets where those sets are disjoint.

These Teacher-authored panels measure short text and terminology for an initial comparison. The sentence metrics include normalized exact match, character similarity and critical token preservation. Character similarity does not establish semantic adequacy. The term panel accepts only listed variants and may undercount other correct renderings. These panels are excluded from training.

The `context-transfer-v1.tsv` panel follows the same contrastive method with four different source words. It is frozen for the contrastive continuation comparison.

The `translation-transfer-v1.tsv` panel freezes six new sentence and short passage groups to check for broader translation trade-offs after context training.

The refinement confirmation adds [German-source technical passages](refine-german-source-v1.tsv)
and [context contrasts](refine-context-confirmation-v1.tsv). The German-source passages exercise
negation, operation order, assembly geometry, and literal values. The context panel varies the
intended meaning without changing the source sentence. Both panels are kept separate from the
supplier originals and have no role in the training curriculum.
