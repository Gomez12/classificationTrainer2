# Terminology continuation review

Training ran 504 updates over 2,016 exposures from 84 translation groups. The matched 60-request development test increased character similarity from 0.7874 to 0.8094 and normalized exact matches from 2 to 3. Exact placeholders increased from 29 to 33 of 36. See the checkpoint receipt. Both models struggled with the meaning of heat-shrink tubing. The continuation produced “heat gun” in English and an incorrect German wrench term. It still sometimes translates identifier names.

## Decision

test a single demonstration prompt that shows literal placeholder copying in the requested language pair. Compare on the development requests with identical model weights and keep only if the paired results support it.
