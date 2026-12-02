"""Wrap approved multilingual terms in matched catalog sentences."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

WRAPPERS = (
    {"nl": 'De catalogus vermeldt het artikel als “{}”.', "fr": 'Le catalogue présente l’article comme « {} ».',
     "en": 'The catalogue lists the item as “{}”.', "de": 'Der Katalog führt den Artikel als „{}“.',},
    {"nl": 'Neem “{}” op als omschrijving op de bestelbon.', "fr": 'Indiquez « {} » comme description sur le bon de commande.',
     "en": 'Enter “{}” as the description on the purchase order.',
     "de": 'Geben Sie „{}“ als Beschreibung auf dem Bestellschein an.',},
    {"nl": 'Gebruik “{}” als titel van de nieuwe productpagina.', "fr": 'Utilisez « {} » comme titre de la nouvelle page produit.',
     "en": 'Use “{}” as the title of the new product page.', "de": 'Verwenden Sie „{}“ als Titel der neuen Produktseite.',},
    {"nl": 'Onder “{}” vindt u de bijbehorende artikelen.', "fr": 'Vous trouverez les articles correspondants sous « {} ».',
     "en": 'You can find the corresponding items under “{}”.',
     "de": 'Unter „{}“ finden Sie die zugehörigen Artikel.',},
    {"nl": 'De benaming “{}” staat op het etiket van de zending.', "fr": 'La désignation « {} » figure sur l’étiquette de l’envoi.',
     "en": 'The name “{}” appears on the shipment label.', "de": 'Die Bezeichnung „{}“ steht auf dem Versandetikett.',},
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("labels", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.labels.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    picked = set()
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        fields = ("group", "context", "nl", "fr", "en", "de")
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: sha256(("sentence:" + item["group"]).encode()).digest()):
            family = row["group"].split("-")[1]
            if family in picked:
                continue
            variant = int(sha256(family.encode()).hexdigest()[:6], 16) % len(WRAPPERS)
            writer.writerow({**row, **{language: template.format(row[language])
                                       for language, template in WRAPPERS[variant].items()}})
            picked.add(family)
    print(f"{len(picked)} sentence groups anchored to training-only terminology.", flush=True)


if __name__ == "__main__":
    main()
