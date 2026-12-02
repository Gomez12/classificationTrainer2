# Prompt variation decision

With the source continuation, the retrieved example scored 0.5764 character similarity and two literal-token failures on 18 development requests. A target-language prose instruction scored 0.5433 and three failures. Greedy with the ordinary schema remained stronger on these metrics. The surface-format changes still corrupted the abbreviated pegboard label. Keep the original prompt.

Train another continuation with twelve reviewed original Makita titles and twenty abbreviation-oriented groups, alongside the original-source curriculum and the existing replay set. This targets the persistent source abbreviation and compact dimension errors without showing the held-out source passages.
