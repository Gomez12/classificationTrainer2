# Long formatted passages

On 36 requests from three groups, linewise translation preserved layout in 34 cases versus 19 in a single full-text decode. It dropped character similarity from 0.7566 to 0.6225, and exact placeholder preservation from 12/12 to 8/12. The selected checkpoint sometimes translated preceding context instead of a short heading or copied an earlier placeholder into a later line. A full-text decode also made domain mistakes, such as replacing shelf locks with bolts, but kept more of the source passage together. Do not select the linewise variant.

## Decision

perform one final specialization for the compressed catalog wording that failed on original inputs. Continue from the general expanded reference, replay its existing curriculum, and add 20 new abbreviations-and-units groups. Use a distinct development panel and a protected short-title confirmation split. This is a specialized test of source-style robustness.
