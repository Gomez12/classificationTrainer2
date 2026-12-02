# Frozen compact-title comparison

The contrast adapter reached 0.4960 versus 0.4805 character similarity for the expanded reference, while literal-token failures rose from six to eight on 72 matched requests. Expanding reviewed abbreviations before running the expanded reference reached 0.4867 and one literal-token failure. Some corrected tokens were still attached to the wrong terms, so the change cannot be counted as semantic accuracy.

## Decision

Continue with the distinct context disambiguation check. Then test the abbreviation transform on six previously unmeasured original short titles to see if the literal-token gain transfers beyond Teacher-authored text.
