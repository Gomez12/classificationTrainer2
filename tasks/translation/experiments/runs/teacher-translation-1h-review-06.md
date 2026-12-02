# Fidelity continuation review

The second continuation completed 648 updates, 2,592 exposures, and 108 groups. Its copy-prompt arm reached 0.8141 character similarity versus 0.8063 for the terminology adapter with that prompt. However, exact placeholders fell from 36 to 35 and the unassisted arm declined against the earlier continuation. In inspected directions the challenger omitted “before dismantling the pump” and converted both named placeholders into ordinary French words. A few instructions improved but the character advantage does not establish better meaning preservation.

## Decision

freeze the terminology continuation plus the conditional copy prompt for independent comparison. Measure both the prompt and the weight change by comparing the previous expanded checkpoint, the new checkpoint with the original prompt, and the new checkpoint with the conditional copy prompt on the 96 frozen requests.
