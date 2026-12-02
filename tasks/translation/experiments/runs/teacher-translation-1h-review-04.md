# Literal-copy prompt review

The single demonstration preserved literal placeholders on 36 of 36 development requests, up from 33/36 with the same adapter. Character similarity was 0.8063 versus 0.8094 and exact matches fell from 3 to 1. A digitally equivalent German output kept the identifiers but left the English verb “Set” in one direction. Another English output changed written ordinals into digits. The prompt remains a candidate runtime override for requests with named placeholders only.

The source sampling found 4,623 NL–FR GTIN matches and 66 EN–FR matches in three 128 MiB prefixes. Many NL–FR rows contain Dutch fallback or are size variants of the same fastener. The EN–FR matches are concentrated in U-bolts. Identifier matches alone add little independent language or domain breadth here; raw matches were excluded from training.

## Decision

try an English pivot on the six other language pairs because several English-involving directions score better on this development panel. Evaluate whether it transfers technical meaning or compounds errors. Guard the two legs against changing placeholders.
