# Frozen sentence and prose review

On ten independent frozen groups, 120 matched requests, mean character similarity increased from 0.3637 to 0.7137. Exact matches rose from zero to two. Critical-token failures fell from 75 to five. All five remaining failures involved changing or removing the literal placeholder `{wire}`; there were no critical-token failures on the two-sentence panel in this test.

Representative improved response: Dutch “De drukbegrenzingsklep opent bij 160 bar.” became the correct English “The pressure relief valve opens at 160 bar.” Meaning errors nevertheless remain, even where token checks pass. The adapter substituted thread lubricant for threadlocker and translated lowering pallet-truck forks as packing pallets. In a two-sentence logistics passage it retained B7 and 90 cm while mistranslating empty crates as loose brackets.

Decision: keep the expanded adapter experimental. Perform the separately frozen context test with an empty-context control to see whether the adapter distinguishes senses when the source text is identical.
