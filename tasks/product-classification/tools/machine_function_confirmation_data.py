"""Freeze fictional tool-function contrasts before measuring the experimental search."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from archive_trial import reader
from framework.datasets.registry import read_jsonl
from framework.methodology.state import ROOT, digest, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products


SESSION = "teacher-five-minute-20261121"
NAME = "supplier-powered-tool-function-decision-v1"
BASE = "v0.4.43-portable-bearing-hinge-rc.1"
BASE_SHA256 = "810e9ccf14ad53fac27074dcd50dcac3ed677561d9f8adfd207fd0b686ec81e3"
CORD = "17148/17280/17293/17294"
BATTERY = "17148/17149/17168/17169"
PIVOT = "17148/17149/17180/17182"
ORDINARY = "17148/17149/17227/17230"
ROTARY = "17148/17280/17295/17296"
DEMOLITION = "17148/17280/17297/17298"
CASES = (
    (CORD, "nl-NL", "zip", "230 V Combihamer", "Combihamer met drie standen voor steenwerk, afzuigkoppeling los meegeleverd.",
     {"SpecificationHeader": "Stand voor hamerboren en een aparte stand voor beitelen. De machine zelf zit in de verpakking.", "Aandrijving": "netspanning", "aantal instelbare beitelstanden": "28"}, "A corded supplied drill-and-chisel combination."),
    (CORD, "de-DE", "xml", "220 V Kombihammer", "Kombihammer im Gerätekoffer mit eigenem Netzkabel.",
     {"Spannung": "220", "Betriebsarten": "Schlagbohren und Meißelmodus"}, "A corded tool with both operating modes."),
    (CORD, "en", "json", "Combination rotary hammer mains", "Combination rotary hammer with removable depth guide.",
     {"specification": "Hammer drilling and independent chiselling mode, corded mains motor.", "Voltage": "230"}, "Declared mains and both physical functions."),
    (CORD, "fr", "zip", "Perforateur-burineur secteur", "Perforateur-burineur avec capteur de stabilité du foret.",
     {"Tension": "230 V", "Mode de burinage": "burinage actif", "SpecificationHeader": "Perçage à percussion dans la maçonnerie et burinage."}, "A supported dual-function mains tool."),
    (BATTERY, "nl-NL", "zip", "18 V accucombihamer", "Accucombihamer, complete motorunit met vaste schakelaar.",
     {"Aandrijving": "draadloze accu", "SpecificationHeader": "Hamerboren in steen en een aparte stand voor beitelen."}, "A separate battery variant of the supported tool."),
    (BATTERY, "nl-NL", "xlsx", "Accu combihamer 36 V", "Combihamer op accu, boorhouder en beitelhouder zijn dezelfde kraag.",
     {"Aandrijving": "accu", "SpecificationHeader": "Heeft hamerboren en beitelen als onafhankelijke schakelmogelijkheden.", "aantal instelbare beitelstanden": "16"}, "Battery operated and capable of both listed functions."),
    (BATTERY, "en", "xml", "Combination rotary hammer cordless", "Combination rotary hammer with battery cradle and two grips.",
     {"Power source": "cordless battery", "Specification": "Hammer drilling and chiselling mode included."}, "The sold article is a cordless combination machine."),
    (BATTERY, "fr", "json", "Perforateur-burineur à batterie", "Perforateur-burineur pour lots de chantier avec alternateur sur batterie.",
     {"Alimentation": "batterie", "specification": "Perçage à percussion et burinage séparés."}, "Both working capabilities on the supplied battery tool."),
    (PIVOT, "nl-NL", "zip", "4 V schroevendraaier", "Schroevendraaier met vaste motor en rubberen bedieningsring.",
     {"SpecificationHeader": "Voor precisiewerk aan een kast. Handgreep met knikmogelijkheid. Ingebouwde 2 Ah Li-ion accu.", "Handgreep": "knikbare handgreep"}, "The powered screwdriver body hinges at the handle."),
    (PIVOT, "nl-NL", "xlsx", "Accu schroevendraaier", "Schroevendraaier met herlaadbare eindcel, verstelbare lichaamsvorm.",
     {"Platform": "accu", "SpecificationHeader": "Een zwenkbare handgreep laat gebruik recht of in een hoek toe."}, "Adjustable articulated form with a battery."),
    (PIVOT, "de-DE", "xml", "Akkuschrauber mit Klappgelenk", "Akkuschrauber, komplettes Gerät mit Li-Zelle.",
     {"Spannung": "4 V", "Specification": "Schwenkbarer Griff mit mechanischem Haltepunkt."}, "The cordless tool explicitly has a pivoting handle."),
    (PIVOT, "en", "json", "Electric screwdriver with battery", "Electric screwdriver with compact bit holder, tool body supplied.",
     {"Power source": "battery", "specification": "Pivoting handle with straight and angled positions."}, "An expressly articulated powered hand tool."),
    (PIVOT, "fr", "zip", "Visseuse électrique à batterie", "Visseuse électrique à tête légère, charge par contacts.",
     {"Alimentation": "batterie", "SpecificationHeader": "Une poignée articulée pivote à deux positions."}, "The offered screwdriver pivots and is cordless."),
    (PIVOT, "nl-NL", "zip", "Schroevendraaier 3,7 V", "Schroevendraaier met een motor en lamphouder. Het gereedschap wordt in één doos geleverd.",
     {"SpecificationHeader": "Klein model voor servicemonteurs; de verlichting schakelt na dertig seconden uit. Extra fijn afstelwiel. Verpakking bevat een doosje adapters zonder slagsysteem. Lijn voor montage in schakelpanelen. De knikmogelijkheid komt uit een mechanisch scharnier in de greep. Een ingebouwde Li-ion accu levert spanning."}, "The long description still explicitly declares physical articulation and a built-in battery."),
    (ORDINARY, "nl-NL", "zip", "Schroevendraaier op accu", "Schroevendraaier met vaste rechte greep.",
     {"Aandrijving": "accu", "Handgreep": "vaste cilindergreep", "Knikstand": "nee"}, "An ordinary non-articulated battery screwdriver."),
    (ORDINARY, "en", "xlsx", "Electric cordless screwdriver", "Electric screwdriver with a straight insulated handle.",
     {"Power source": "battery", "Handle type": "fixed", "Specification": "No pivoting handle or joint."}, "Explicit lack of a pivot excludes knikschroefmachine."),
    (ORDINARY, "fr", "zip", "Visseuse électrique à batterie", "Visseuse électrique avec poignée rigide et moteur arrière.",
     {"Alimentation": "batterie", "SpecificationHeader": "Sans poignée articulée."}, "The grip is a fixed construction."),
    (ROTARY, "nl-NL", "zip", "230 V Boorhamer", "Boorhamer met hamerboren, omschakelbare snelheidsregeling.",
     {"Aandrijving": "netspanning", "Beitelfunctie": "nee", "Boorstand": "actief"}, "The sold tool has rotary percussion and no chisel-only mode."),
    (ROTARY, "nl-NL", "zip", "230 V Combihamer type R", "Combihamer platform, productvariant bevat alleen een boormodus met slag.",
     {"Aandrijving": "netspanning", "Beitelfunctie": "geen stand", "aantal instelbare beitelstanden": "0", "SpecificationHeader": "Kan hamerboren. Uitdrukkelijk niet beitelen."}, "Variant evidence overrides the product-series name."),
    (ROTARY, "en", "json", "Corded rotary hammer", "Mains rotary hammer, no chisel or demolition mode supplied.",
     {"Power source": "mains", "Hammer drilling": "yes", "Chisel mode": "no"}, "A corded rotary hammer has no supplied chisel function."),
    (DEMOLITION, "nl-NL", "xml", "Elektrische breekhamer 230 V", "Breekhamer met vaste slaggenerator, zonder draaifunctie.",
     {"Aandrijving": "netspanning", "Beitelfunctie": "ja", "Boorstand": "nee"}, "A hammer with chiseling but no rotary drive."),
    (DEMOLITION, "nl-NL", "zip", "Breekhamer 230 V", "Breekhamer met platte sleufbeitel. Niet bedoeld om te boren.",
     {"Aandrijving": "netspanning", "Beitelfunctie": "actief", "Boorbereik": "niet van toepassing"}, "The tool performs demolition but no drilling."),
    (None, "nl-NL", "zip", "Combihamer", "De omschrijving noemt twee machineversies, een op accu en een op 230 V. Deze inkoopregel geeft de gekozen versie niet aan.",
     {"SpecificationHeader": "Hamerboren en beitelen inbegrepen bij beide."}, "The supplier provides no settled power source."),
    (None, "nl-NL", "zip", "Onderdeel combihamer", "Compatibel met bestaande combihamers. Het onderdeelnummer en de fysieke vorm staan niet op de bon.",
     {"SpecificationHeader": "Het hostgereedschap gebruikt 230 V en kan hamerboren en beitelen.", "Leveringsregel": "onbekend onderdeel"}, "Only the host is known."),
    (None, "en", "xlsx", "Bracket for combination rotary hammer", "Compatibility information only. Actual item could be a case clip or a mounting support.",
     {"Power source": "230 V host", "Specification": "The host offers hammer drilling and chiselling mode."}, "No specific supplied attachment is identified."),
    (None, "nl-NL", "zip", "4 V Schroevendraaier", "Uitvoering onbekend. De serie heeft een knikbare handgreep of een rechte greep.",
     {"Aandrijving": "accu", "Handgreep": "keuze vast of zwenkbaar", "SpecificationHeader": "De geselecteerde uitvoering is niet opgegeven."}, "The actual grip implementation has not been selected."),
    (None, "de-DE", "xml", "Kombihammer Ersatzteil", "Ersatzteil für Kombihammer, Nummer nicht angegeben.",
     {"Spannung": "230", "Betriebsarten": "Schlagbohren und Meißelmodus am Grundgerät"}, "Compatibility statements do not establish the sold component."),
    (None, "fr", "json", "Perforateur-burineur", "Perforateur-burineur de série non choisie. Possible sur batterie ou secteur.",
     {"Alimentation": "batterie ou secteur", "specification": "Perçage à percussion et burinage sur les deux."}, "Conflicting offered power sources remain ambiguous."),
)


SUPPLY_CASES = (
    (BATTERY, "nl-NL", "zip", "SDS accucombihamer", "Complete accucombihamer, kunststof draagkoffer los.",
     {"Nominale accuspanning": "24 V", "Max. boordiameter in beton": "24 mm", "Trillingsniveau, beitelen": "7,2 m/s²"}, "A dedicated article battery field and two measured operating functions."),
    (BATTERY, "de-DE", "xml", "Kombihammer Einsatzgerät", "Kombihammer mit eingesetztem Motormodul.",
     {"Akkuspannung": "36 V", "Betriebsarten": "Schlagbohren und Meißelmodus"}, "A battery-powered combination rotary machine."),
    (BATTERY, "fr", "xlsx", "Perforateur-burineur de chantier", "Perforateur-burineur équipé du mécanisme de frappe et d'un sélecteur.",
     {"Tension nominale batterie": "48 V", "SpecificationHeader": "Perçage à percussion et burinage confirmés."}, "The independently declared tool power is a nominal battery voltage."),
    (CORD, "nl-NL", "zip", "Combihamer type WM", "Boor- en beitelhamer met opspanklem. Verstelbare aanslag.",
     {"Voedingskabel": "6,3 m", "Max. boordiameter in beton": "30 mm", "Trillingsniveau, beitelen": "12 m/s²"}, "The supplied tool uses its own mains cord and supports drilling and chiseling."),
    (CORD, "en", "json", "Combination rotary hammer masonry tool", "Combination rotary hammer with dual selector and motor body.",
     {"Mains cable length": "420 cm", "specification": "Hammer drilling and independent chiselling mode."}, "Direct cable extent belongs to the supplied mains machine."),
    (PIVOT, "nl-NL", "zip", "Schroevendraaier met vouwgreep", "De complete schroevendraaier kan in twee handposities vergrendeld worden.",
     {"Batterijspanning": "5,0 V", "Handgreep": "knikbare handgreep", "SpecificationHeader": "Zwenkbare handgreep gemonteerd op de motorbehuizing."}, "Battery voltage and selected articulated handle are both explicit."),
    (None, "nl-NL", "zip", "Combihamer", "De twee leverbare voedingsvarianten worden op dezelfde bon aangeboden. De bijbehorende variant is niet gekozen.",
     {"Nominale accuspanning": "18 V", "Voedingskabel": "5 m", "SpecificationHeader": "Beide bieden hamerboren en beitelen."}, "Conflicting power evidence makes the individual article unavailable."),
    (None, "nl-NL", "xlsx", "Combihamer uit voorraad", "Combihamer. De toepassing kan zowel op locatie als in de werkplaats zijn. Voeding nog niet ingevuld.",
     {"Nominale accuspanning": "0 V", "Voedingskabel": "0,0 m", "SpecificationHeader": "De opties zijn hamerboren en beitelen."}, "Zero values do not establish any rated supply."),
    (ROTARY, "nl-NL", "zip", "230 V Combihamer geboorde variant", "Combihamer familie: voor deze uitvoering alleen draaiende slag.",
     {"Voedingskabel": "5 m", "Max. boordiameter in beton": "20 mm", "Trillingsniveau, beitelen": "0,0 m/s²", "Beitelfunctie": "nee"}, "A disabled or zero-valued chisel mode does not prove the combination tool."),
    (None, "nl-NL", "zip", "Montagesteun voor combihamer", "Compatibel met werktuiglichamen voor verschillende verwisselbare delen. Welke montageplaat geleverd wordt ontbreekt.",
     {"Nominale accuspanning": "20 V", "Boordiameter beton": "28 mm", "SpecificationHeader": "De host kan hamerboren en beitelen."}, "Host power and mechanical capabilities do not name the sold item."),
    (ORDINARY, "nl-NL", "zip", "Schroevendraaier compact", "De complete schroevendraaier heeft een vaste rechte greep.",
     {"Batterijspanning": "4 V", "Handgreep": "niet knikbare handgreep", "SpecificationHeader": "Constructie is eendelig met de motorbehuizing."}, "A fixed-handle battery tool belongs to the ordinary screwdriver class."),
    (None, "en", "json", "Combination rotary hammer fixture", "The line documents a configuration. It is unclear whether it is the complete tool body or a powered accessory.",
     {"Battery voltage": "18", "Mains cable length": "not set", "specification": "Previous equipment supports hammer drilling and chiselling mode."}, "Capabilities of previous equipment do not identify the supplied item."),
)


def key(row):
    values = row["input"]
    return sha256(f"{values['name'].casefold()}\n{values['description'].casefold()}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supply-fields", action="store_true")
    extension = parser.parse_args().supply_fields
    dataset = "supplier-powered-tool-supply-confirmation-v1" if extension else NAME
    base_cases = SUPPLY_CASES if extension else CASES
    identity = "SUPPLY" if extension else "FUNCTION"
    task = ROOT / "tasks/product-classification"
    destination = task / "datasets/checkdata/goldensynthetic"
    bundle = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != BASE_SHA256:
        raise ValueError("The confirmed normalization release changed")
    with gzip.open(bundle / manifest["catalog"]["path"], "rt", encoding="utf-8") as stream:
        nodes = json.load(stream)["nodes"]
    rows = []
    for index, (expected, language, form, title, description, attributes, rationale) in enumerate(base_cases, 1):
        if expected and (expected.count("/") != 3 or not nodes.get(expected, {}).get("nl-NL")):
            raise ValueError(f"Expected a real official leaf at case {index}")
        rows.append({"id": f"SYN-TOOL-{identity}-{index:03}",
            "group": f"tool-{identity.casefold()}-confirmation-{index:03}",
            "format": form, "language": language, "segment": "Machines",
            "catalog_family": expected.rsplit("/", 1)[0] if expected else None, "expected": expected,
            "label_status": "teacher_verified_synthetic", "source_profile": "fictional-machinery",
            "rationale": rationale, "input": {"name": title, "description": description, "attributes": attributes}})
    checks = 0
    used = {key(row) for row in rows}
    if len(used) != len(rows):
        raise ValueError("Duplicate output fixture")
    for directory in (destination, task / "datasets/syntheticdata", task / "datasets/checkdata/golden"):
        for file in directory.glob("*.jsonl"):
            if file.name == f"{dataset}.jsonl":
                continue
            for row in read_jsonl(file):
                if isinstance(row.get("input"), dict) and {"name", "description"} <= row["input"].keys():
                    checks += 1
                    if key(row) in used:
                        raise ValueError(f"The frozen confirmation set repeats input from {file.name}")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        parsed = supplier_products(rows, Path(scratch), reader(bundle, "tool_function_catalog_runtime"))
    file = destination / f"{dataset}.jsonl"
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(destination / f"{dataset}.manifest.json", {
        "id": dataset, "version": "1.0.0", "split": "goldensynthetic", "evaluation_split": "confirmation",
        "origin": "Independent fictional articles and near neighbors frozen before evaluation.",
        "intended_use": "Confirm whole-tool and variant function grounding across four source formats. Excluded from training.",
        "license": "Repository-authored fictional test data", "session": SESSION,
        "location": file.relative_to(task).as_posix(), "sha256": digest(file),
        "records": len(rows), "groups": len(rows), "positives": sum(bool(row["expected"]) for row in rows),
        "insufficient": sum(not row["expected"] for row in rows),
        "families": len({row["catalog_family"] for row in rows if row["catalog_family"]}),
        "formats": dict(Counter(row["format"] for row in rows)), "languages": dict(Counter(row["language"] for row in rows)),
        "catalog_version": manifest["catalog"]["version"], "catalog_sha256": manifest["catalog"]["sha256"],
        "parser_manifest_sha256": BASE_SHA256, "verified_parsing": len(parsed) == len(rows),
        "prior_examples_checked_for_exact_name_description_overlap": checks,
    })
    print(len(rows), len(parsed), digest(file))


if __name__ == "__main__":
    main()
