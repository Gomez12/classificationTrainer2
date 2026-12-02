# Compact reranking and German class captions

## Status

Experimental, December 2, 2026.

## Decision

The experimental class pipeline retrieves up to 256 ETIM classes for the requested version. It scores interleaved 32-class menus using a compact LoRA trained on catalog-derived examples and independently labelled DirtyInput products. Each class score is relative to the no-fit response from the same menu.

The final judge sees a menu of 64 classes. The menu retains the first 32 retrieved classes and fills the remaining positions with high-scoring alternatives. The chosen classes keep their original retrieval order. A small rank prior resolves cases where class scores are close.

For German product records, the class prompt can display a reviewed German caption alongside the official English name. This prompt resource is version-filtered by class code. Reported class codes, labels and feature contracts come from the authoritative catalog for the requested release.

The sealed rc.3 candidate applies the wide ranking path to German records. Its non-German class search keeps the first 64 original candidates. Two fresh transfer panels evaluated this language routing.

## Consequences

The scoring adapter and the class and feature adapters share a single base model. The compact ranking gives candidates after position 64 a route to the final decision and adds inference work per product. Explicitly selected release pointers allow local testing of a sealed policy with its pinned catalogs, index, and model weights. The value menu remains capped at 128 typed candidates.

Training uses catalog-derived examples and narrow, evidence-based labels from the German and Dutch DirtyInput files. Protected supplier records and the independently authored confirmation products are evaluated outside the training process.

The session report records matched results for the baseline, German captions, and learned reranking, including classes recovered from later shortlist positions and findings on audited feature values.
