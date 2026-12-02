# Expanded synthetic curriculum review

The second independent rank-8 training run completed 288 updates on 576 translation requests from 48 groups, with two passes. Mean character similarity on the 48 matched development requests increased from 0.6903 to 0.7234. Both adapters had two exact matches and no critical-token failures. The improvement remains modest. The expanded adapter still translates a cable gland as a cable clamp or wrench. “Elastic washer” is an improvement over “elastic pad” on French to English, but several other directions still name a different part.

The source alignment yielded 1,826 candidate Dutch/French/English labels across 617 parent categories. Shared identifiers alone do not establish equivalence. Examples rejected during review include French “ouvert” where the Dutch and English refer to a closed hook, and a French brick wheelbarrow paired with a Dutch brick carrier.

Decision: compare a third independent rank-8 adapter using the expanded synthetic curriculum plus manually reviewed source-derived technical labels, with German equivalents supplied by the Teacher. Keep the same development panel and reserve confirmation for the selected adapter.
