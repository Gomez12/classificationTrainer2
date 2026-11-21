"""Freeze independently authored fictional articles before running inference."""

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
NAME = "certified-hardware-operator-independent-v1"
BASE = "v0.4.37-explicit-compatibility-rc.1"
EXPECTED_BUNDLE = "adaf9d76a1506d30a15a7c8cf673393e264e3d532c7d93d1c07e1b3a292a5d19"
TITLE = "Europrofielcilinder dubbel"
HINGE = "Kogellagerscharnier"
A_B = {"Lengte zijde (A)": "43 mm", "Lengte zijde (B)": "63 mm"}
ROLE = "Soort profielcilinder"
CERTIFICATE = "Keurmerk profielcilinder"
CASES = (
    ("2508/2514/2531/2535", TITLE, "Aan elk uiteinde zit een cilinderkern met stiften. Twee originele stiftsleutels meegeleverd.",
     "Geleverde mechanische cilinder met keurmerk SKG*.", {"Normering": "SKG*", **A_B}, "Both ends have ordinary keyed cores at grade one."),
    ("2508/2514/2540/2545", "Profielcilinder dubbel", "Met vaste stiftkernen en symmetrische meenemer. Kartonnen of kunststof transportdoos leverbaar.",
     "Deze cilinder is gekeurd SKG2.", {"SKG": "SKG2", ROLE: "Dubbele profielcilinder", **A_B}, "The box option leaves the grade-two conventional article fixed."),
    ("2508/2514/2559/2562", TITLE, "Bediening aan de twee zijden met gewone inkepingssleutels. Familie met variabele lengtes.",
     "De sleutelvariant in dit artikel is SKG 3 gecertificeerd.", {"Certificaat": "SKG 3", "Lengte zijde A": "46 mm", "Lengte zijde B": "82 mm"}, "Clearly conventional full cylinder at grade three."),
    ("2508/2514/2531/2534", "Profielcilinder dubbel knop", "De vaste draaischijf op de binnenkern is functioneel. Keuze uit donkere en lichte lak.",
     "SKG 1 betreft deze mechanische uitvoering.", {CERTIFICATE: "SKG 1", "Lengte knopzijde": "55 mm", "Lengte zijde zonder knop": "31 mm"}, "The knob is fixed and the optional finish is cosmetic."),
    ("2508/2514/2540/2544", "Profielcilinder dubbel met knop", "Uit de fabriek met duimknop aan deurzijde. De getande stiftsleutel past in het buitenfront.",
     "Artikeltest SKG ** voor de getoonde knopuitvoering.", {"Keurmerk": "SKG **", "Knopmodel": "plat ovaal", **A_B}, "Grade two, standard outside key and integral inside thumb-turn."),
    ("2508/2514/2559/2567", "Profielcilinder dubbel knop SKG3", "Binnengreep vastgekeurd. De buitencilinder opent met conventionele getande sleutel.",
     "De adapterplaat kan afzonderlijk als extra worden besteld.", {"Normering": "SKG3", ROLE: "Dubbele profielcilinder met knop", "Knopmodel": "kort geribbeld"}, "Grade-three knob cylinder with unrelated accessory."),
    ("2508/2514/2540/2555", TITLE, "Mechanische cilinder met twee steekkernen. Dezelfde symmetrische sleutel gaat er aan twee zijden in.",
     "Deze maatcombinatie is vrijgegeven als SKG 2.", {"Certificaat": "SKG 2", "Sleuteltype": "keersleutel", **A_B}, "Grade two and reversible keyed operation at both ends."),
    ("2508/2514/2559/65265", "Profielcilinder dubbel SKG 3", "In beide sluitfronten is een keersleutelkern ingebouwd. Eventuele reservebril apart verpakt.",
     "De uitgevoerde cilinder heeft activiteit met keersleutel.", {"SKG": "SKG 3", "Sleuteltype": "keersleutel", ROLE: "Dubbele profielcilinder"}, "The exact grade-three reversible cylinder is explicitly supplied."),
    ("2508/2861/3109/3114", HINGE, "Twee stalen lagerpatronen en doorlopende pen met sluitkap. De verpakking zit per scharnier of omdoos.",
     "Scharnier met markering SKG1 op het blad.", {"Lagering": "kogellagers", "Keurmerk": "SKG1", "Afwerking": "poederzwart"}, "Steel balls and a grade-one stamp establish the sold hinge."),
    ("2508/2861/3115/3116", "Veiligheidsscharnier met kogellager", "Stalen opbouwscharnier. Gelagerde bus rond de pen is met kogels opgesloten.",
     "Scharnier SKG 2 voor deze productieuitvoering.", {"Lagering": "kogellager met stofring", "Normering": "SKG 2"}, "Grade-two ball-bearing hinge with explicit structure."),
    ("2508/2861/3125/3128", HINGE, "Met drie afgeronde knopen en twee stalen kogellagers. Zelfdragende stalen vleugels.",
     "Fysieke montage is getest volgens SKG ***.", {"Lagering": "dubbele kogellagering", "Certificaat": "SKG ***", "Breedte": "96 mm"}, "Grade-three load-rated hinge with ball bearings."),
    ("2508/2514/2540/2546", "Profielcilinder enkel SKG2", "Werkt aan de buitenzijde met getande sleutel. De achterzijde is een gesloten schroefvlak.",
     "Afgewerkte enkele stiftcilinder draagt SKG2.", {"Certificaat": "SKG2", ROLE: "Enkele profielcilinder", "Werkende zijden": "1"}, "One active end excludes a double-cylinder recovery."),
    ("2508/2514/2540/226225", "Rondprofielcilinder dubbel", "Twee ronde kernen voor dezelfde stiftsleutel. Een volledig ronde doorsnede zonder europrofielneus.",
     "Deze losse rondcilinder draagt SKG 2.", {"Certificaat": "SKG 2", "Doorsnede": "rond", **A_B}, "A grade-two round profile belongs to its own official family leaf."),
    ("2508/2514/2571/353445", "Profielcilinder dubbel elektronisch", "Op beide fronten zit een badgeopnemer. Herkent de transponder zonder enig mechanisch sleutelbedieningsdeel.",
     "Cilinder met geïntegreerde elektronica, SKG 3.", {"Keurmerk": "SKG 3", "Bediening": "contactloze badge", **A_B}, "Electronics rule out a conventional mechanical certificate leaf."),
    ("2508/2861/3075/3078", "Nylon lagerscharnier", "Ringen uit PA6 om de pin. Nylonring werkt als glijvlak zonder stalen kogels.",
     "Het scharnier met nylonlagers is getest SKG 2.", {"Lagering": "nylon", "Keurmerk": "SKG 2"}, "Independent bearing material excludes ball bearings."),
    ("2508/2861/3081/3084", "Nylon lagerscharnier SKG***", "Geschroefde scharnierplaat met zwarte slijtvaste nylonschijven. De discs dragen rechtstreeks op de knopen.",
     "Met nylonlagers getest als SKG ***.", {"Lagering": "nylon schijflagers", "Certificaat": "SKG ***"}, "The three-star hinge uses a nylon bearing and has no special surface treatment."),
    ("2508/2861/3093/3094", HINGE, "Binnenkastscharnier met twee gesloten kogellageringen. Servicebon voor een ongetoetste uitvoering.",
     "Deze variant heeft geen SKG keurmerk.", {"Lagering": "stalen kogellagers", "Normering": "geen SKG-keuring"}, "No security rating has been declared for the hinged article."),
    (None, TITLE, "De bestelregistratie moet nog kiezen tussen duimknop of de tweede cilinderkern voor een sleutel.",
     "Beide beschikbare uitvoeringen zijn SKG 2.", {"Certificaat": "SKG 2", **A_B}, "The delivered rotary actuator is unspecified."),
    (None, TITLE, "Schroefnok en twee fronten op schets. Aangeboden binnenbediening: een sleutelopening dan wel vaste draaiknop.",
     "De serie-eis voor beide alternatieven luidt SKG***.", {"Keurmerk": "SKG***", **A_B}, "The drawing leaves a concrete actuation choice open."),
    (None, "Profielcilinder dubbel SKG2", "Het leveringsformulier bevat nog geen gekozen binnenfront. De binnenopties zijn in het kenmerk opgesomd.",
     "Beide in de offerte opgenomen typen zijn SKG2.", {"SKG": "SKG2", "Binnenbediening": "draaiknop of sleutelopening", **A_B}, "A dedicated field has two options and no sold selection."),
    (None, "Profielcilinder dubbel", "De sleutels kunnen in deze afmetingen aan twee kanten worden ingestoken. Nog te bestellen serie, werkelijke variant nog niet geregistreerd.",
     "SKG1 of SKG2 per aanvraag, af te stemmen bij bestelling.", {"Keurmerk": "SKG1 / SKG2", **A_B}, "Two offered security grades remain possible."),
    (None, HINGE, "Constructietekening toont nylon maar artikelkop noemt ballagers. Er is geen bevestigde materiaallijst.",
     "Voorlopig gereserveerd als SKG 2.", {"Lagering": "kogellager of nylon", "Certificaat": "SKG 2"}, "Neither bearing construction is chosen."),
    (None, TITLE, "Klasse geldt alleen voor een nog te kiezen buitenplaat. Voor deze cilinder zelf is de testuitslag nog leeg.",
     "SKG 3 voor de voorgestelde buitenplaat. Cilinder n.n.b.", {CERTIFICATE: "SKG 3", **A_B}, "The only written certificate refers to a separate host component."),
    (None, "Servicekit cilinder", "Onderhoudsregel met nog onbekend onderdeel. Geschikt voor metalen draaiknopcilinders en gewone sleutelmodellen.",
     "Passend bij cilinders SKG 2. Inhoud niet ingevuld.", {"Keurmerk": "SKG 2", "Leveringsregel": "onderdeel niet bepaald"}, "Compatibility and rating of the host do not identify the item."),
)


CONFIRMATION = (
    ("2508/2514/2531/2535", "Profielcilinder dubbel SKG1", "De sleutelloper bedient aan beide kanten dezelfde vaste meenemer. Zie lengte op de messing behuizing.",
     "Stiftkernen, mechanische bediening aan beide zijden.", {"Keurmerk": "SKG1", "Lengte zijde A": "55 mm", "Lengte zijde B": "33 mm"}, "Grade one with mechanical keyed cylinders at both ends."),
    ("2508/2514/2540/2545", TITLE, "Beide sluitkernen zijn getand en onafhankelijk bereikbaar. Afzonderlijke sleutelkaarten horen erbij.",
     "De hier geleverde stiftcilinder is SKG 2.", {"Normering": "SKG 2", "Bediening": "twee getande sleutels", ROLE: "Dubbele profielcilinder"}, "Conventional grade-two double cylinder in the supplied article."),
    ("2508/2514/2559/2562", "Profielcilinder dubbel SKG 3", "Twee profielopeningen met gewone uitsparingssleutels. Afzonderlijke meenemerpen in het cilindermidden.",
     "Deze uitgevoerde cilinder is geschikt voor buitenmontage.", {"SKG": "SKG 3", "Lengte zijde A": "56 mm", "Lengte zijde B": "81 mm"}, "The article is a grade-three ordinary keyed cylinder."),
    ("2508/2514/2531/2534", "Profielcilinder dubbel knop", "Vaste gegoten draaigreep met afgevlakte rand aan interieurzijde. Geslepen sleutel aan de andere zijde.",
     "Het uitgevoerde knopmodel heeft SKG *.", {"Keurmerk": "SKG *", "Bediening binnenzijde": "duimknop", ROLE: "Dubbele profielcilinder met knop"}, "The integral knob and stated first grade identify the leaf."),
    ("2508/2514/2540/2557", "Profielcilinder dubbel met knop", "Appelvormige greep vastgezet aan de interne as, op het buitenvlak past een symmetrische insteeksleutel.",
     "De uitgevoerde knopcilinder draagt SKG2.", {"Certificaat": "SKG2", "Sleuteltype": "keersleutelsysteem", "Knopmodel": "appeldraai", **A_B}, "A physically fixed knob and reversible keyed external operation at grade two."),
    ("2508/2514/2559/65265", TITLE, "Bij montage draait een mechanische nok vanuit beide sluitzijden. Cilinderlichaam met keersleutelprofiel.",
     "Duidelijke markering op het geleverde profielhuis is SKG 3.", {CERTIFICATE: "SKG 3", "Sleuteltype": "keersleutel", **A_B}, "A rated reversible-key double profile with neither integral knob nor electronics."),
    ("2508/2861/3109/3114", HINGE, "Schuine montagevleugels en twee kogellagerringen op de opneempin. Bladmaat 76 x 38 mm.",
     "Teststempel op het scharnierblad: SKG 1.", {"Lagering": "twee kogellagers", "Certificaat": "SKG1"}, "Distinct grade-one article with steel ball bearings."),
    ("2508/2861/3115/3116", "Veiligheidsscharnier kogellager", "Montagevleugel met zes vastgezette boutgaten. De pen draait in stalen lagerkogels.",
     "Geleverd kogellagerscharnier is getest als SKG**.", {"Lagering": "afgedicht kogellager", "SKG": "SKG**"}, "Grade two and explicit steel bearing mechanism."),
    ("2508/2861/3125/3128", HINGE, "Twee lagerbussen met stalen kogelkring en mechanisch geborgde scharnierpen. Openingshoek 165 graden.",
     "Het opgebouwde scharnier draagt op beide platen SKG3.", {"Lagering": "groefkogellager", "Certificaat": "SKG3"}, "The third security grade applies to the completed ball-bearing hinge."),
    ("2508/2514/2540/2546", "Profielcilinder enkel met stiftmechanisme", "Een sleutelfront tegenover een blinde kop voor de deurplaat. Los verkocht.",
     "De halve cilinder is SKG ** gekeurd.", {"Keurmerk": "SKG **", ROLE: "Profielcilinder enkel", "Type bediening": "eenzijdig met stiftsleutel"}, "The commercial article has exactly one active key end."),
    ("2508/2514/2571/353444", "Profielcilinder dubbel SKG2", "Twee werkende afsluitmodules lezen toegangspasjes. Elektrisch bekrachtigingssignaal naar de meenemer.",
     "Certificering SKG2 voor de dubbele profielcilinder.", {"Normering": "SKG2", "Sluitmechanisme": "RFID-lezer met badge", **A_B}, "Electronic grade-two leaf with actuation only in a structured role field."),
    ("2508/2514/2571/353445", "Profielcilinder dubbel met digitale bediening", "Transponders aan weerszijden. Ciphouder met zijn spoel zit fabrieksmatig in het profiel.",
     "Grade op de geleverde digitale cilinder: SKG 3.", {CERTIFICATE: "SKG 3", "Type bediening": "contactloos", **A_B}, "Electronic double cylinder rated three stars."),
    ("2508/2514/2515/2520", "Profielcilinder dubbel met gevaarfunctie", "Overbrengingskoppeling voor bediening terwijl de sleutel van de andere kant blijft zitten.",
     "De uitvoering heeft geen aparte veiligheidswaardering.", {ROLE: "Dubbele profielcilinder", "Gebruik": "nood- en gevarenfunctie", **A_B}, "The actual emergency function differentiates the unrated cylinder."),
    ("2508/2861/3075/3078", "Nylon lagerscharnier SKG 2", "De glijringen van hard polyamide liggen tussen de scharnierogen. Geen rollende delen aanwezig.",
     "Het tweebladige nylon scharnier draagt SKG 2.", {"Keurmerk": "SKG 2", "Lagering": "nylon ring"}, "A separately listed grade-two nylon bearing."),
    ("2508/2861/3081/3084", "Nylon lagerscharnier met lange vleugel", "Eendelige langplaat, verchroomde scharnierpen, draagbussen uit nylon.",
     "Scharnier getest als SKG3, met nylon glijvlak.", {"Certificaat": "SKG3", "Lagering": "nylon glijlager"}, "Third-rated nylon hinge with no special catalog finish."),
    ("2508/3293/3407/3410", "Garagedeurslot profielcilinder", "Complete garagedeurvergrendeling met grendelas. Profieluitsparing biedt ruimte voor de externe cilinder.",
     "De cilinder zelf wordt los besteld.", {"Leveringsregel": "volledig garagedeurslot", "Type bediening": "met apart profielcilindermechanisme"}, "The sold article is the whole garage door lock."),
    (None, "Profielcilinder dubbel", "De leverbon geeft de bedieningskeuze alleen als aanvullende tabel. De bestelling heeft geen optiecode.",
     "Voor beide modellen staat SKG 2 geregistreerd.", {"Bediening binnenzijde": "stiftsleutel dan wel duimknop", "Keurmerk": "SKG 2", **A_B}, "The explicit alternative in a different dedicated field remains undecided."),
    (None, TITLE, "De staalafmetingen zijn bevestigd. De klant moet de binnenbediening nog uit de keuzelijst selecteren.",
     "Kwalificatie van beide typen: SKG 3.", {"Type bediening": "draaiknop / sleutelopening", "Keurmerk": "SKG 3", **A_B}, "The slash denotes alternatives and the actual request is unresolved."),
    (None, "Profielcilinder dubbel met binnenoptie", "Bestelblad zonder gekozen bedieningswijze. De cilindertekening gaat uit van hetzelfde huis bij beide opties.",
     "Deze maat wordt zowel met sleutelbediening als met draaiknop geleverd.", {"Certificaat": "SKG 2", "Specificatie": "variantbekend na bestelling", **A_B}, "A choice between two operating mechanisms is still open."),
    (None, "Profielcilinder dubbel", "Onderzocht als voorbeeld voor een nieuwe deur. Werkelijke uitvoering ontbreekt op de leverbon.",
     "Dit model noemt SKG 2 uitsluitend voor het bijbehorende aluminium schild.", {"Keurmerk": "SKG 2", **A_B}, "Only the surrounding plate has the quoted certificate."),
    (None, "Dubbel profielonderdeel", "Artikelregel verwijst naar modulair cilinderhuis. Accessoirelijst is nog incompleet en er is geen geselecteerde inhoud.",
     "Passend bij bestaande profielcilinders SKG **.", {"Keurmerk": "SKG 2", "Leveringsregel": "onbekend onderdeel"}, "Host information does not identify the supplied part."),
    (None, HINGE, "Totale schets voor goedkeuring. Op de bevestiging staat alleen dat levering met een alternatief lager kan volgen.",
     "Montage is opgegeven als SKG 3.", {"Normering": "SKG 3", "Lagering": "nylon of kogellager", "Afwerking": "gecoat"}, "The article could use either of two catalog bearing types."),
    (None, TITLE, "Orderregel zonder gekozen sleuteltype. Het kwaliteitsdocument noemt de serie en twee afmetingen.",
     "Op aanvraag als SKG1 of als SKG2 leverbaar.", {"Keurmerk": "SKG1 / SKG2", "Bediening": "conventionele stiften", **A_B}, "The certification level of the sold article is not assigned."),
    (None, "Opbouwslot serviceonderdeel", "Betreft technische vervanging voor meerdere slotseries. Op de lijst staat geen onderdeelbenaming.",
     "Compatibel met verschillende cilinders en kastsloten.", {"Leveringsregel": "niet vastgesteld", "Materiaal": "staal"}, "The offered host roles cannot resolve the sold component."),
)


def content_signature(row):
    fields = row["input"]
    return sha256("\n".join((fields["name"], fields["description"])).casefold().encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow-up", action="store_true")
    follow_up = parser.parse_args().follow_up
    name = "certified-hardware-operator-independent-v2" if follow_up else NAME
    case_set = CONFIRMATION if follow_up else CASES
    revision = 2 if follow_up else 1
    task = ROOT / "tasks/product-classification"
    directory = task / "datasets/checkdata/goldensynthetic"
    bundle = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != EXPECTED_BUNDLE:
        raise ValueError("The confirmed parser changed")
    parse = reader(bundle, "hardware_confirmation_runtime")
    with gzip.open(bundle / manifest["catalog"]["path"], "rt", encoding="utf-8") as stream:
        nodes = json.load(stream)["nodes"]
    rows = []
    for index, (leaf, title, description, header, attributes, rationale) in enumerate(case_set, 1):
        if leaf is not None and (leaf.count("/") != 3 or not nodes.get(leaf, {}).get("nl-NL")):
            raise ValueError(f"Missing official Dutch leaf for case {index}")
        rows.append({
            "id": f"SYN-HARDWARE-OP-C{revision}-{index:03}",
            "group": f"hardware-operator-independent-{index:03}" if revision == 1 else f"hardware-operator-follow-up-{index:03}",
            "catalog_family": leaf.rsplit("/", 1)[0] if leaf else None,
            "format": "zip", "language": "nl-NL", "segment": "Hang- en Sluitwerk",
            "expected": leaf, "label_status": "teacher_verified_synthetic",
            "source_profile": "fictional-dutch-hardware-tabular", "rationale": rationale,
            "input": {"name": title, "description": description, "attributes": {"SpecificationHeader": header, **attributes}},
        })
    seen = {content_signature(row) for row in rows}
    if len(seen) != len(rows):
        raise ValueError("Duplicate synthetic articles")
    checks = 0
    for folder in (directory, task / "datasets/checkdata/golden", task / "datasets/syntheticdata"):
        for path in folder.glob("*.jsonl"):
            if path.name == f"{name}.jsonl":
                continue
            for prior in read_jsonl(path):
                if isinstance(prior.get("input"), dict) and {"name", "description"} <= prior["input"].keys():
                    checks += 1
                    if content_signature(prior) in seen:
                        raise ValueError(f"Prior input overlap in {path.name}")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        parsed = supplier_products(rows, Path(scratch), parse)
    file = directory / f"{name}.jsonl"
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    receipt = {
        "id": name, "version": 1, "split": "goldensynthetic", "evaluation_split": "confirmation",
        "origin": "Fictional Dutch table records and adjacent controls written without challenger outputs.",
        "intended_use": "Frozen confirmation of already offered rated hardware. Never used for training.",
        "license": "Repository-authored fictional evaluation data", "session": SESSION,
        "location": file.relative_to(task).as_posix(), "sha256": digest(file), "records": len(rows),
        "positives": sum(bool(row["expected"]) for row in rows), "insufficient": sum(not row["expected"] for row in rows),
        "groups": len({row["group"] for row in rows}),
        "families": len({row["catalog_family"] for row in rows if row["catalog_family"]}),
        "catalog_version": manifest["catalog"]["version"], "catalog_sha256": manifest["catalog"]["sha256"],
        "parser_manifest_sha256": EXPECTED_BUNDLE, "verified_parsing": True,
        "detected_input_languages": dict(Counter(product.language for product in parsed.values())),
        "prior_records_checked_for_exact_name_and_description_overlap": checks,
    }
    write_json(directory / f"{name}.manifest.json", receipt)
    print(receipt)


if __name__ == "__main__":
    main()
