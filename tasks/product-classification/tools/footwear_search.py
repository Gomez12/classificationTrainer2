"""Use explicit safety footwear grade and geometry as catalog constraints."""

from functools import lru_cache
import re


GRADE = re.compile(r"\b(?:SB|S[1-7](?:P[LS]?|[LS])?)\b", re.IGNORECASE)
NEGATED_GRADE = re.compile(
    r"\b(?:geen|niet|not|without|kein\w*|ohne|sans|pas)\s+(?:normklasse\s+|grade\s+|klasse\s+)?"
    + GRADE.pattern,
    re.IGNORECASE,
)
GEOMETRY = {
    "7819/8370/8410": re.compile(
        r"\b(?:(?:hoog|hoge)\s+veiligheidsschoen\w*|veiligheidsschoen\w*\s+hoog|enkelho(?:og|g)\w*|"
        r"ankle[- ]high|above the ankle|knöchelho(?:ch|h)\w*|ho(?:ch|h)\w* sicherheitsschuh\w*|"
        r"sicherheitsschuh\w* hoch|chaussure\w* de sécurité haute\w*)\b", re.IGNORECASE,
    ),
    "7819/8370/8426": re.compile(
        r"\b(?:lage\s+(?:veiligheids|werk)schoen\w*|veiligheidsschoen\w*\s+laag|onder de enkel|"
        r"below the ankle|low[- ](?:cut|safety shoe)|halbhoch\w*\s+sicherheitsschuh\w*|"
        r"chaussure\w* de sécurité basse\w*)\b", re.IGNORECASE,
    ),
    "7819/8370/8371": re.compile(
        r"\b(?:veiligheidslaar\w+|veiligheidslaars|tot de kuit|wellington\w*|calf[- ]high|"
        r"sicherheitsstiefel\w*|wadenhoch\w*|botte\w* de sécurité)\b", re.IGNORECASE,
    ),
}
GENERIC_NAMES = {
    "7819/8370/8410": "veiligheidsschoen hoog",
    "7819/8370/8426": "veiligheidsschoen laag",
    "7819/8370/8371": "veiligheidslaars",
}
NON_PRODUCT = re.compile(
    r"\b(?:inlegzool|insoles?|schoenveter\w*|shoelace\w*|laces for|replacement sole|"
    r"semelle de rechange|ersatzsohle\w*)\b", re.IGNORECASE,
)
SPECIALIZED_FOOTWEAR = re.compile(
    r"\b(?:laslaar\w*|lasschoen\w*|laswerk|weld(?:er|ing)\w*|schweiß\w*|soudu\w*|"
    r"souder|kettingzaag\w*|chainsaw\w*|schnittschutz\w*|bûcher\w*|metatarsal\w*|"
    r"metaalvrij|metal[- ]free|hi[- ]vis(?:ibility)?|high visibility)\b", re.IGNORECASE,
)
SAFETY_FOOTWEAR = re.compile(
    r"\b(?:veiligheidsschoen\w*|veiligheidslaar\w*|werkschoen\w*|veiligheidsneus|"
    r"safety (?:wellington|shoe|boot)\w*|protection (?:shoe|boot)\w*|"
    r"sicherheitsschuh\w*|sicherheitsstiefel\w*|(?:chaussure|botte)\w* de sécurité)\b",
    re.IGNORECASE,
)
QUALIFYING_FIELDS = {
    "name", "naam", "article name", "articlename", "description", "omschrijving", "beschreibung",
    "veiligheidsklasse", "beschermingsklasse", "schutzklasse", "safety class", "classe de sécurité",
}


@lru_cache(maxsize=8)
def grade_index(catalog, generic_only=False):
    index = {}
    conflicting = set()
    for leaf in catalog.leaves:
        parent = leaf.rsplit("/", 1)[0]
        if parent not in GEOMETRY:
            continue
        form, _, final_term = catalog.nodes[leaf].get("nl-NL", "").rpartition(" ")
        if generic_only and form.casefold() != GENERIC_NAMES[parent]:
            continue
        if GRADE.fullmatch(final_term):
            key = (parent, final_term.upper())
            if key in index:
                conflicting.add(key)
            index[key] = leaf
    return {key: leaf for key, leaf in index.items() if key not in conflicting}


def footwear_candidate(catalog, product, *, generic_only=False):
    evidence = []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        if field.casefold() in QUALIFYING_FIELDS:
            evidence.append(value)
    explicit = " ".join(evidence)
    if not explicit or NON_PRODUCT.search(explicit) or NEGATED_GRADE.search(explicit):
        return None
    if generic_only and (SPECIALIZED_FOOTWEAR.search(explicit) or not SAFETY_FOOTWEAR.search(explicit)):
        return None
    families = [family for family, pattern in GEOMETRY.items() if pattern.search(explicit)]
    grades = {grade.upper() for grade in GRADE.findall(explicit)}
    if len(families) != 1 or len(grades) != 1:
        return None
    return grade_index(catalog, generic_only).get((families[0], grades.pop()))


class AnchoredFootwearSearch:
    """Offer the model the unique catalog path supported by both safety attributes."""

    def __init__(self, candidate):
        self.candidate = candidate

    def retrieve(self, evidence, limit, language):
        return [(self.candidate, 3.0)]
