"""Prepare controlled menu changes for unambiguous supplier sale roles."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


TITLES = {"name", "naam", "bezeichnung", "désignation", "artikelname", "product", "produit",
          "productnaam", "article name", "nom"}
DETAILS = {"description", "omschrijving", "beschreibung", "descriptionlong", "langtext"}
SUPPLIED = re.compile(
    r"(?:^|(?<=\.)\s+|(?<=;)\s+)(?:geleverd artikel|supplied unit|supplied item|"
    r"geliefert wird|lieferung|article livré|article fourni)\s*:\s*"
)
ORDERED = re.compile(
    r"^(?:bestelregel en geleverde uitvoering|ordered and stated supplied variant|"
    r"bestellt und geliefert|geliefert|variante commandée et déclarée livrée)\s*:\s*"
)
NAME_ONLY = (
    "alleen de genoemde artikelnaam wordt verkocht", "supply is limited to the named item",
    "geliefert wird nur der genannte artikel", "seul l'article nommé est vendu",
)
REFERENCE = re.compile(
    r"^(?:vergelijkingsmodel|related model|vergleichsmodell|vergleich|modèle de référence)\s*:\s*"
)
AVAILABLE = re.compile(r"^(?:leverbare uitvoeringen|available versions|lieferbare varianten|versions disponibles)\s*:\s*")
UNSELECTED = re.compile(r"\.\s+(?:geen uitvoering gekozen|ordered version unspecified|keine auswahl|choix non indiqué)[.!]?$")
NEUTRAL = {"assortiment op aanvraag", "stock assortment", "sortiment auf anfrage", "assortiment sur demande"}


@dataclass(frozen=True)
class Role:
    action: str
    path: str | None = None


class CatalogRoles:
    def __init__(self, catalog):
        self.leaves = defaultdict(set)
        self.families = defaultdict(set)
        for path in catalog.leaves:
            parent = path.rpartition("/")[0]
            for locale in catalog.languages:
                _, _, group, label = catalog.labels(path, locale)
                if group:
                    self.families[literal(group)].add(parent)
                if label:
                    self.leaves[literal(label)].add(path)

    def leaf(self, text):
        key = literal(text)
        paths = self.leaves.get(key) or self.leaves.get(key.removesuffix("."))
        return next(iter(paths)) if paths and len(paths) == 1 else None

    def inspect(self, evidence):
        title, details = set(), set()
        for part in evidence.split(" | "):
            key, separator, value = part.partition(": ")
            if not separator or not value:
                continue
            name = literal(key)
            if name in TITLES:
                title.add(literal(value))
            elif name in DETAILS:
                details.add(literal(value))
        if len(title) != 1 or len(details) != 1:
            return Role("no uniquely stated roles")
        name, body = next(iter(title)), next(iter(details))
        target = self.leaf(name)
        if selected := ORDERED.match(body):
            ordered = self.leaf(body[selected.end():])
            if target and ordered and target != ordered and target.rpartition("/")[0] == ordered.rpartition("/")[0]:
                return Role("conflicting supplied variant")
        if available := AVAILABLE.match(body):
            if absence := UNSELECTED.search(body):
                options = [self.leaf(item) for item in body[available.end():absence.start()].split(" / ")]
                if len(options) == 2 and all(options) and options[0] != options[1]:
                    if not target and options[0].rpartition("/")[0] == options[1].rpartition("/")[0]:
                        return Role("unselected variants in one family")
        if match := SUPPLIED.search(body):
            sold = self.leaf(body[match.end():])
            family_matches = sold and sold.rpartition("/")[0] in self.families.get(name, ())
            if sold and (target == sold or (not target and (name in NEUTRAL or family_matches))):
                return Role("explicit supplied variant", sold)
        if target and (reference := REFERENCE.match(body)):
            mention, _, scope = body[reference.end():].rpartition(". ")
            peer = self.leaf(mention)
            if peer and peer != target and scope.removesuffix(".") in NAME_ONLY:
                if peer.rpartition("/")[0] == target.rpartition("/")[0]:
                    return Role("named item with separate reference", target)
        if name == "sortiment auf anfrage" and " / " in body:
            options = [self.leaf(item) for item in body.split(" / ")]
            if len(options) == 2 and all(options) and options[0] != options[1]:
                if options[0].rpartition("/")[0] == options[1].rpartition("/")[0]:
                    return Role("unselected variants in one family")
        return Role("no uniquely stated roles")


REVIEW_ACTIONS = {"conflicting supplied variant", "unselected variants in one family"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    roles = CatalogRoles(catalog)
    panels = {}
    for name, panel in config["panels"].items():
        rows, types = [], Counter()
        metrics = defaultdict(Counter)
        for row in normalized_rows(panel):
            base = row["menu"]
            role = roles.inspect(row["evidence"])
            menu = merge_menu([role.path], base, width=8) if role.path else base
            review = role.action in REVIEW_ACTIONS
            for key in ("all", row["scope_evidence"]):
                record_measure(metrics[key], menu, base, row["expected"])
                metrics[key].update({"modified": menu != base, "review_veto": review,
                                     "eligible_review_veto": review and bool(row["expected"]),
                                     "valid_promoted_path": role.path is not None and role.path == row["expected"],
                                     "wrong_promoted_path": role.path is not None and role.path != row["expected"]})
            types[role.action] += 1
            rows.append({**row, "candidate_menu": menu, "explicit_role_reason": role.action, "role_review_veto": review})
        panels[name] = {"panel": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", rows),
                        "metrics": metrics, "roles": types, "input_panel": panel}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "panels": panels, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Checked raw sale roles against exact present catalog variant captions",
                   hill_metrics={key: panel["metrics"]["all"]["modified"] for key, panel in panels.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
