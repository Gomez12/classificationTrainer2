# Abbreviated catalog titles

The catalog adapter completed 408 updates from 68 group IDs and 1,632 exposures. On 48 paired development translations, character similarity was 0.5177 versus 0.5212 for the expanded reference. It traded some improved wording for other semantic regressions. A French ground-stake title improved to “Ground peg for marking tape,” but neither model handled all of the terse titles reliably. In one Dutch-to-English example the new model turned four pieces into “4 ft” even though the digit was retained. The literal digit metric did not catch that unit error.

## Decision

Do not take the catalog adapter to the protected confirmation split. Keep the previous adapter as the general reference. Retain the narrow placeholder challenger and all experimental checkpoints. No further bounded adaptation was selected because the latest focused comparison showed no benefit and more independent source-grounded translations are needed to evaluate the remaining meaning failures.
