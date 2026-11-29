"""Measure catalog-family evidence for selected captions that span several families."""

from collections import defaultdict

from hill_confidence_compatibility_audit import INLINE_HOST_FIELD, evidence_roles
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_inline import split_fields


FEATURES = (
    "unresolved_family_caption",
    "selected_family_corroborated",
    "competing_family_corroborated",
    "unresolved_caption_with_host",
)


def family(leaf):
    return leaf.rpartition("/")[0]


class FamilyEvidence:
    def __init__(self, catalog, terms):
        self.terms = terms
        self.item_captions = {}
        self.aliases = defaultdict(set)
        self.sections = {}
        self.families = {}
        for leaf in catalog.leaves:
            labels = {tuple(terms(label)) for label in catalog.nodes[leaf].values()}
            labels.discard(())
            self.item_captions[leaf] = labels
            for caption in labels:
                self.aliases[tuple(sorted(caption))].add(family(leaf))
            group = family(leaf)
            if group not in self.families:
                section = family(group)
                self.families[group] = self.label_phrases(catalog.nodes[group].values())
                self.sections[group] = self.label_phrases(catalog.nodes[section].values())

    def label_phrases(self, labels):
        return frozenset(" ".join(self.terms(label)) for label in labels if self.terms(label))

    def measure(self, original, recovered, leaf):
        product, host = evidence_roles(recovered)
        if " | " not in original:
            _, inline = split_fields(original, INLINE_HOST_FIELD)
            host.extend(value for values in inline.values() for value in values)
        names = [" " + " ".join(self.terms(value)) + " " for value in product]
        observed = {caption for caption in self.item_captions[leaf]
                    if any(f" {' '.join(caption)} " in value for value in names)}
        alternatives = {group for caption in observed for group in self.aliases[tuple(sorted(caption))]}
        if len(alternatives) < 2:
            return (0.0,) * len(FEATURES)

        group = family(leaf)
        traces = names + [" " + " ".join(self.terms(value)) + " " for value in host]
        caption_terms = {" ".join(caption) for caption in self.item_captions[leaf]}

        def unique_support(current):
            others = alternatives - {current}
            family_terms = self.families[current].difference(*(self.families[other] for other in others))
            section_terms = self.sections[current].difference(*(self.sections[other] for other in others))
            specific = (family_terms | section_terms) - caption_terms
            return any(f" {phrase} " in value for phrase in specific for value in traces)

        selected = unique_support(group)
        competing = any(unique_support(other) for other in alternatives - {group})
        unresolved = not selected and not competing
        return float(unresolved), float(selected), float(competing), float(unresolved and bool(host))
