"""Identify normalized evidence independently of synthetic identifiers or brands."""

from hashlib import sha256

from breadth_datasets import folding


def training_evidence_key(row):
    parts = []
    for field in row["evidence"].split(" | "):
        name = field.partition(": ")[0].casefold().removeprefix("product property ").strip()
        if name not in {"brand", "merk", "marque", "marke"}:
            parts.append(folding(field))
    return sha256("|".join(parts).encode()).digest()
