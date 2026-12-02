# Translation training examples

The initial 14 groups are Teacher-authored parallel passages. Representative concepts come from the DirtyInputData profile: zinc-plated fasteners and wall plugs from the Bär export, fixing caps from the Dutch webshop export, hinges and workwear from the English and French webshop exports, chain care and cutting oil from WD-40 and hardware samples, safety wear and workshop equipment from supplier categories, and pneumatic cylinders from the catalog domain. The passages are newly written. Translations are Teacher-authored in all four languages.

The experiment expands each group into the 12 directed requests. Each group and all its translations belong to one split. The golden synthetic file uses separate concepts and passages.

The expansion adds 34 further groups spanning power tools, PPE, fasteners, industrial maintenance and a few general contexts. The separate catalog experiment adds 25 reviewed labels derived from locally supplied catalogs by matching leaf and parent IDs, checking semantic equivalence and supplying a German equivalent. The local generated TSV can be rebuilt using `tools/align_terms.py --reviewed` with the task-local source reader packages on `PYTHONPATH`.

The contrastive continuation adds 16 senses from eight ambiguous terms. It uses context to select each sense and replays the expanded sentence curriculum. Both senses are kept together in training. The context transfer panel uses different source words.
