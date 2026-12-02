"""Construct ETIM decisions from source evidence and a release-specific catalog."""

from collections import defaultdict
import math
import re
import unicodedata
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sparse_normalize


CLASS_LIMIT = 64
MAX_CLASS_LIMIT = 256
FEATURE_LIMIT = 128
CLASS_CHOICES = tuple(f"{index:03d}" for index in range(1, MAX_CLASS_LIMIT + 1))
CHOICES = CLASS_CHOICES[:FEATURE_LIMIT]
UNKNOWN = "X"
RELEASE = re.compile(r"ETIM\s*[- ]?\s*(\d+)(?:\.0)?", re.IGNORECASE)
NUMBER = r"(?<![\w.,])[-+]?\d+(?:[.,]\d+)?(?!\w|[.,]\d)"


def compact(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def label(entry, locale="en"):
    labels = entry["labels"]
    key = next((key for key in labels if key.lower().split("-")[0] == locale), "EN")
    return labels.get(key) or next(iter(labels.values()), "")


def typed_values(kind, values):
    if kind == "Alphanumeric" and len(values) == 1:
        return values[0]
    if kind == "Logical" and len(values) == 1 and values[0].lower() in {"true", "false"}:
        return values[0].lower() == "true"
    if kind not in {"Numeric", "Range"} or len(values) != (1 if kind == "Numeric" else 2):
        return None
    try:
        numbers = [float(value.replace(",", ".")) for value in values]
    except ValueError:
        return None
    if not all(map(math.isfinite, numbers)):
        return None
    if kind == "Numeric":
        return numbers[0]
    if numbers[0] <= numbers[1]:
        return numbers
    return None


class ClassSearch:
    """Retrieve class candidates from IXF captions and training-product vocabulary."""

    def __init__(self, catalogs, rows):
        self.indexes = {}
        by_release = defaultdict(lambda: defaultdict(list))
        for row in rows:
            by_release[row["version"]][row["class_id"]].append(row["evidence"][:360])
        for version, catalog in catalogs.items():
            docs, keys = [], []
            for code, entry in catalog["Class"].items():
                keys.append(code)
                docs.append(" ".join([*entry["labels"].values(), *entry["synonyms"]]))
                # One document per distinct caption keeps short specialist terms visible.
                for example in list(dict.fromkeys(by_release[version][code]))[:48]:
                    keys.append(code)
                    docs.append(example)
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                         dtype=np.float32)
            matrix = sparse_normalize(vectorizer.fit_transform(docs))
            self.indexes[version] = vectorizer, matrix.T.tocsr(), keys

    def lookup(self, version, evidence, limit=CLASS_LIMIT):
        vectorizer, matrix, keys = self.indexes[version]
        query = vectorizer.transform([evidence])
        scores = (query @ matrix).tocoo()
        best = {}
        for index, score in zip(scores.col, scores.data):
            code = keys[index]
            best[code] = max(score, best.get(code, 0))
        return sorted(best, key=lambda code: (-best[code], code))[:limit]


def safe_evidence(text):
    return " ".join(text.replace("<|", "‹|").replace("|>", "|›").split())


def class_prompt(catalog, release, evidence, options, locale):
    captions = []
    for choice, code in zip(CLASS_CHOICES, options):
        entry = catalog["Class"][code]
        captions.append(f"{choice}: {label(entry, locale)}")
    return (f"Select the ETIM {release} class for the product itself. "
            f"Answer with the three-digit option code. Choose X when none fits.\n"
            f"Product: {safe_evidence(evidence)}\n" + "\n".join(captions))


def feature_options(catalog, spec, kind, evidence, locale, *, expanded_numeric=False):
    if kind == "Alphanumeric":
        evidence_words = compact(evidence)
        padded = f" {evidence_words} "
        words = set(evidence_words.split())
        ranked = []
        for value in spec["values"]:
            entry = catalog["Value"].get(value)
            if not entry:
                continue
            captions = [compact(name) for name in entry["labels"].values() if name]
            exact = any(caption and f" {caption} " in padded for caption in captions)
            overlap = max((len(words.intersection(caption.split())) for caption in captions), default=0)
            ranked.append((not exact, -overlap, value, label(entry, locale)))
        if not ranked or all(candidate[0] for candidate in ranked):
            return []
        return [(value, caption) for _, _, value, caption in sorted(ranked)[:FEATURE_LIMIT]]
    if kind == "Logical":
        return [(True, "Yes"), (False, "No")]
    return numeric_options(catalog, spec["unit"], kind, evidence, expanded=expanded_numeric)


MEASUREMENT_SCALES = (
    {"mm": 1.0, "cm": 10.0, "m": 1000.0},
    {"mg": .001, "g": 1.0, "kg": 1000.0},
    {"w": 1.0, "kw": 1000.0},
    {"ma": .001, "a": 1.0},
    {"mv": .001, "v": 1.0, "kv": 1000.0},
)


def numeric_options(catalog, unit_id, kind, evidence, *, expanded=False):
    unit = catalog["Unit"].get(unit_id, {})
    symbols = {symbol.casefold(): 1.0 for symbol in unit.get("symbols", {}).values() if symbol}
    for group in MEASUREMENT_SCALES:
        expected = next((scale for symbol, scale in group.items() if symbol in symbols), None)
        if expected:
            symbols.update({symbol: scale / expected for symbol, scale in group.items()})
            break
    suffix = (r"\s*(" + "|".join(sorted(map(re.escape, symbols), key=lambda symbol: (-len(symbol), symbol)))
              + r")(?!\w)") if symbols else ""
    number = NUMBER if not suffix else r"(?<![\w.,])[-+]?\d+(?:[.,]\d+)?"
    range_pattern = f"({NUMBER})\\s*(?:–|—|…|\\.\\.|to|bis|tot|à|-)\\s*({number}){suffix}"
    if kind == "Range":
        pattern = range_pattern
    elif kind == "Numeric":
        pattern = f"({number}){suffix}"
    else:
        return []

    options = []
    def add(value, caption):
        numbers = value if isinstance(value, list) else [value]
        if all(math.isfinite(number) for number in numbers) and len(options) < FEATURE_LIMIT and not any(
            value == prior for prior, _ in options
        ):
            options.append((value, caption))

    for found in re.finditer(pattern, evidence, flags=re.IGNORECASE):
        values = found.groups()
        multiplier = symbols[values[-1].casefold()] if symbols else 1.0
        result = typed_values(kind, list(values[:-1] if symbols else values))
        if isinstance(result, list):
            add([round(value * multiplier, 12) for value in result], found.group().strip())
        elif result is not None:
            add(round(result * multiplier, 12), found.group().strip())
    if kind == "Numeric" and symbols and unit_id:
        separator = r"\s*[×x]\s*"
        dimensions = f"({number}){separator}({number}){separator}({number}){suffix}"
        for found in re.finditer(dimensions, evidence, flags=re.IGNORECASE):
            multiplier = symbols[found.group(4).casefold()]
            for index, value in enumerate(found.groups()[:3], 1):
                result = typed_values("Numeric", [value])
                if result is not None:
                    add(round(result * multiplier, 12), f"{value} {found.group(4)} (dimension {index} of {found.group()})")
    if expanded and kind == "Numeric" and symbols:
        if set(symbols) & {"mm", "cm", "m"}:
            pair = f"({number})\\s*[×x]\\s*({number}){suffix}"
            for found in re.finditer(pair, evidence, flags=re.IGNORECASE):
                multiplier = symbols[found.group(3).casefold()]
                for index, value in enumerate(found.groups()[:2], 1):
                    parsed = typed_values("Numeric", [value])
                    if parsed is not None:
                        add(round(parsed * multiplier, 12),
                            f"{value} {found.group(3)} (dimension {index} of {found.group()})")
        for found in re.finditer(range_pattern, evidence, flags=re.IGNORECASE):
            bounds = typed_values("Range", list(found.groups()[:2]))
            if bounds is None:
                continue
            multiplier = symbols[found.group(3).casefold()]
            for endpoint, value in zip(("lower", "upper"), bounds, strict=True):
                add(round(value * multiplier, 12), f"{value:g} {found.group(3)} ({endpoint} bound of {found.group()})")
    return options


def feature_prompt(catalog, release, evidence, class_id, code, options, locale):
    cls = catalog["Class"][class_id]
    feature = catalog["Feature"][code]
    lines = "\n".join(f"{choice}: {caption}" for choice, (_, caption) in zip(CHOICES, options))
    return (f"Select the documented ETIM {release} feature value. "
            "Answer with the three-digit option code. Choose X when the evidence does not establish the value.\n"
            f"Product class: {label(cls, locale)}\nProduct: {safe_evidence(evidence)}\n"
            f"Feature: {label(feature, locale)} ({feature['type']})\n{lines}")


class MultiViewClassSearch:
    """Fuse ranked lexical views over official names, synonyms and model-generated queries."""

    def __init__(self, catalogs):
        self.indexes = {}
        for version, catalog in catalogs.items():
            docs, keys = [], []
            for code, entry in catalog["Class"].items():
                descriptions = list(dict.fromkeys(value for value in entry["labels"].values() if value))
                aliases = list(dict.fromkeys(entry["synonyms"]))
                for caption in dict.fromkeys(descriptions + aliases[:24]):
                    if compact(caption):
                        keys.append(code)
                        docs.append(caption)
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                         dtype=np.float32)
            matrix = vectorizer.fit_transform(docs).T.tocsr()
            self.indexes[version] = vectorizer, matrix, keys

    def lookup(self, version, evidence, translated="", limit=CLASS_LIMIT):
        vectorizer, matrix, keys = self.indexes[version]
        blocks = evidence.split(" | ", 2)
        views = [(blocks[0].strip()[:180], 1.0), (evidence[:420], .65)]
        if translated:
            views = [(translated, 1.40), *views]
            if "," in translated:
                views.append((translated.split(",", 1)[0], .55))
        rankings = vectorizer.transform([text for text, _ in views]) @ matrix
        fused = defaultdict(float)
        for (_, weight), scores in zip(views, rankings):
            best = {}
            for index, score in zip(scores.indices, scores.data):
                code = keys[index]
                best[code] = max(score, best.get(code, 0))
            for rank, code in enumerate(sorted(best, key=lambda key: (-best[key], key))[:max(limit * 2, 24)], 1):
                fused[code] += weight * best[code] / (3 + rank)
        return sorted(fused, key=lambda code: (-fused[code], code))[:limit]
