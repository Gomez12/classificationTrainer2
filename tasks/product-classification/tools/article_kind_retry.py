"""Retry a semantic abstention with a fully corroborated article-role option."""

from time import perf_counter

from article_kind_reserve import ArticleKindReserve, declared_kinds


REVIEW_REASONS = {"no_supported_candidate", "ambiguous_product"}


class ArticleKindRetry:
    def __init__(self):
        self.search = None

    def retry(self, classifier, product, requested, outcome, original):
        entry, = outcome["Classification"]
        paths = original["candidates"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None or len(paths) != 8
                or (entry.get("Reason") or {}).get("Code") not in REVIEW_REASONS
                or len(declared_kinds(product.evidence)) != 1):
            return outcome, original

        started = perf_counter()
        if self.search is None or self.search.lexical is not classifier.search:
            self.search = ArticleKindReserve(classifier.catalog, classifier.search, "article_kind_identity")
        ranked = self.search.retrieve_product(product, 9)
        if (len(ranked) != 9 or [path for path, _ in ranked[:-1]] != paths
                or ranked[-1][0] in paths):
            return outcome, {**original, "seconds": original["seconds"] + perf_counter() - started}

        proposed, _ = ranked[-1]
        retry, info = classifier._classify_once(product, requested, ranked_override=ranked)
        classification, = retry["Classification"]
        detail = classification["EzBaseClassification"]
        leaf = ("/".join(detail[f"Classification{level}Id"] for level in range(1, 5))
                if detail is not None else None)
        accepted = classification["Status"] == "classified" and leaf == proposed
        model_seconds = info["model_seconds"]
        diagnostics = {
            **(info if accepted else original),
            "seconds": original["seconds"] + perf_counter() - started,
            "model_seconds": original["model_seconds"] + (model_seconds or 0.0),
            "review_rescue": "accepted" if accepted else "declined",
            "second_stage": {"status": classification["Status"], "prediction": leaf, "margin": info["margin"],
                             "model_called": model_seconds is not None, "candidates": info["candidates"]},
        }
        return (retry if accepted else outcome), diagnostics
