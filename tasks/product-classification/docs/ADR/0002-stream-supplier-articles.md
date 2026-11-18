# Stream supplier articles before semantic classification

The three supplier exports differ in layout. The two WebshopXML documents nested article variants in product groups, where the generic reader did not identify the article records. The XLSX export uses repeated attribute columns. The input stage needs to preserve article identifiers, product context and source locations before the classifier runs.

The experimental `v0.2.0-streaming-rc.1` bundle dispatches recognized supplier formats to streaming adapters and uses the generic parser for other supported formats. The adapters carry parent-group context into individual articles and omit supplier classification fields from model evidence. The bundle continues to use the pinned catalog and baseline semantic policy.

Run 7 in [the Teacher session report](../../deliverables/CurrentState/session-teacher-review-20261118.html) identified all 49,286 articles across the three supplied exports. A semantic sample of 340 returned schema-valid output and catalog-consistent classifications where issued. Supplier classification accuracy still awaits independently verified labels.

Rebuild the separate candidate with `tools/build_streaming_candidate.py`. Its manifest records the base release and the digest of every sealed file.
