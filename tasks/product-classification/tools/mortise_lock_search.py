"""Use the supplied mortise-lock mechanism and its explicit catalog rating."""

from collections import defaultdict
from functools import lru_cache
import re

from certified_hardware import RATING, ratings, source_fields
from explicit_review import MISSING_RE
from machine_function_search import MachineFunctionSearch
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name


MORTISE_LOCK_MODE = "structured_mortise_lock"
MORTISE_LOCK_FIRST = "structured_mortise_lock_first"
MORTISE_LOCK_RATED = "structured_rated_mortise_lock_first"
LOCK_TITLE = re.compile(r"^(?:cilinder[- ]?insteekslot|insteekslot|veiligheidscilinderslot|veiligheidsslot)\b")
PROFILE = re.compile(r"\b(?:profielcilinder\w*|cilinder[- ]?insteekslot|(?:veiligheids)?cilinderslot|pc\s*\d*|pzw?|pv\d+)\b")
SLIDING = re.compile(r"\b(?:schuifdeur\w*|schuifslot\w*)\b")
HOOK = re.compile(r"\bhaakschoot\w*\b")
PANIC = re.compile(r"\b(?:anti[- ]?)?paniek\w*\b")
SELF_CLOSING = re.compile(r"\bzelf[- ]?sluitend\w*\b")
PASSAGE = re.compile(r"\bloopl?slot\b")
DAY_NIGHT = re.compile(r"\b(?:dag\s*[-–]?\s*en\s*[-–]?\s*nacht\w*|d\s*\+\s*n)\b")
OTHER_SUBTYPE = re.compile(r"\b(?:vrij\s+en\s+bezet|seniorenslot|kastslot|bijzetslot|centraalslot|magnetisch\w*)\b")
UNSOLD_PART = re.compile(r"\b(?:losse voorplaat|losse sluitplaat|alleen de (?:sluitplaat|cilinder)|"
                         r"geschikt voor (?:het |een )?insteekslot|montageplaat voor|voorplaat wordt separaat verkocht)\b")
ROLE_FIELDS = DESCRIPTION_FIELDS | {"uitvoering", "slotbediening", "toepassing", "cilinder", "slotsparing", "extra's"}
CERT_FIELDS = {"skg", "keurmerk", "certificaat", "certificering"}
PACKAGED_LOCK = re.compile(r"\b(?:veiligheids(?:cilinder)?slot|cilinder[- ]?insteekslot|insteekslot)\b")
BODY_DIMENSION = re.compile(r"\bdoornmaat\b[^.]{0,25}\d{2}(?:[.,]\d+)?\s*mm\b")
ROLE_NAMES = {"Cilinder insteek dag- en nachtslot", "Cilinder insteek schuifdeurslot",
              "Cilinder insteek haakschootslot", "Cilinder insteek anti-paniekslot zelfsluitend",
              "Cilinder insteek loopslot", "Cilinder insteek wissel loopslot"}


def sold_subtype(article, specification):
    if OTHER_SUBTYPE.search(article) or (PASSAGE.search(article) and DAY_NIGHT.search(article)):
        return None
    if PANIC.search(article):
        return "Cilinder insteek anti-paniekslot zelfsluitend" if SELF_CLOSING.search(article) else None
    if SLIDING.search(article) and HOOK.search(article + " " + specification):
        return "Cilinder insteek schuifdeurslot"
    if HOOK.search(article):
        return "Cilinder insteek haakschootslot"
    if PASSAGE.search(article):
        return ("Cilinder insteek wissel loopslot" if re.search(r"\bwissel\b", article)
                else "Cilinder insteek loopslot")
    if DAY_NIGHT.search(article) or ("dagschoot" in specification and "nachtschoot" in specification):
        return "Cilinder insteek dag- en nachtslot"
    return None


class MortiseLockEvidence:
    def __init__(self, catalog, require_rating=False):
        self.require_rating = require_rating
        options = defaultdict(list)
        for path in catalog.leaves:
            branch, section, family, label = catalog.labels(path, "nl-NL")
            if branch != "Hang- en Sluitwerk" or section != "Sloten" or label not in ROLE_NAMES:
                continue
            if not normalized_name(family).startswith("cilinder insteeksloten"):
                continue
            claim = ratings(family)
            if len(claim) <= 1:
                options[label, next(iter(claim), 0)].append(path)
        self.options = {key: paths[0] for key, paths in options.items() if len(paths) == 1}

    @lru_cache(maxsize=512)
    def choose(self, product):
        if product.reason or product.language.split("-", 1)[0] not in {"nl", "und"}:
            return None
        fields = source_fields(product.evidence)
        titles = {value for key in TITLE_FIELDS for value in fields.get(key, ())}
        if len(titles) != 1:
            return None
        title, = titles
        normalized_title = RATING.sub("", title).strip(" -")
        if not LOCK_TITLE.match(normalized_title.replace("cilinder insteekslot", "cilinderinsteekslot")):
            return None
        body = " ".join(value for key in sorted(ROLE_FIELDS) for value in fields.get(key, ()))
        article = f"{normalized_title} {body}"
        specification = " ".join([*fields.get("specificationheader", ()), *fields.get("specification", ())])
        if (UNSOLD_PART.search(article) or MISSING_RE.search(f"{article} {specification}")
                or not (PROFILE.search(article) or fields.get("cilinder") == ["ovaal"])):
            return None
        packaged = " ".join(fields.get("wat zit er in de verpakking", ()))
        if not ("insteekslot" in article or "insteeksloten" in fields.get("kind", ())
                or (fields.get("hartafstand") and (fields.get("doornmaat")
                    or (PACKAGED_LOCK.search(packaged) and BODY_DIMENSION.search(specification))))):
            return None
        declared = ratings(title + " " + " ".join(value for key in sorted(CERT_FIELDS) for value in fields.get(key, ())))
        other = ratings(body + " " + specification)
        if len(declared) > 1 or other - declared or (self.require_rating and not declared):
            return None
        subtype = sold_subtype(article, specification)
        return self.options.get((subtype, next(iter(declared), 0))) if subtype else None


class MortiseLockSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, first=False, require_rating=False):
        super().__init__(catalog, lexical)
        self.locks = MortiseLockEvidence(catalog, require_rating=require_rating)
        self.first = first

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if len(original) != limit or limit < 8 or self.query(product) or self.supported_leaf(product):
            return original
        candidate = self.locks.choose(product)
        if not candidate or candidate in dict(original):
            return original
        if self.first:
            paths = [candidate, *(leaf for leaf, _ in original[:-1])]
            return [(leaf, score) for leaf, (_, score) in zip(paths, original, strict=True)]
        return [*original[:-1], (candidate, original[-1][1])]
