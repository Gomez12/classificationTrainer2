# Placeholder marker review

On 60 development requests, the expanded adapter preserved exact placeholders on 29 of 36 eligible requests. The numbered-marker variant fell to 5 of 36 and rejected 31 outputs. For example, the original model occasionally translated {warehouse} as {magazijn} or omitted the route, while the marker variant frequently dropped a bracketed token and failed its validity check. Resolved formatting alone also cannot guarantee faithful technical meaning.

## Decision

reject the marker transform and continue with a pretrained adapter warm start. Add parallel technical prose, German equivalents, literal placeholder examples and six Teacher-translated excerpts from three supplied documents. Replay existing translation groups. Compare on the same development prompts.
