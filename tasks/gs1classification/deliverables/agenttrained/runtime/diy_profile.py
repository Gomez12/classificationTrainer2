"""Resolve Benelux DIY trade item requirements from the pinned GS1 workbook."""

from collections import defaultdict
from decimal import Decimal
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

PROFILE = "benelux-diy-3.1.37.2"
TASK = Path(__file__).resolve().parents[3]
WORKBOOK = "GS1 Data Source Datamodel 3.1.37.2.xlsx.xlsx"
BUNDLE = TASK / "references/raw/benelux-diy/2026-11-14/model.zip"
CACHE = TASK / "assets/cache" / f"{PROFILE}.json"


def text(value):
    return str(value).strip() if value is not None else ""


def yes(value):
    return text(value).casefold() in {"yes", "ja", "1", "true"}


def integer(value):
    return int(value) if type(value) in (int, float) and int(value) == value else None


def compile_diy(bundle):
    import openpyxl

    with ZipFile(bundle) as archive:
        member, = [name for name in archive.namelist() if name.endswith("/" + WORKBOOK)]
        payload = archive.read(member)
    workbook = openpyxl.load_workbook(BytesIO(payload), read_only=True, data_only=True, keep_links=False)
    try:
        fields = {}
        for r in workbook["Fielddefinitions"].iter_rows(min_row=5, values_only=True):
            if not (key := text(r[0])) or not (text(r[3]) or text(r[20])):
                continue
            fields[key] = {"field_id": key, "name_nl": text(r[3]), "name_en": text(r[20]), "name_fr": text(r[33]),
                           "technical_path": text(r[25]) or None, "bms_id": text(r[38]) or None,
                           "format": text(r[7]), "min_length": integer(r[8]), "max_length": integer(r[9]),
                           "precision": integer(r[10]), "unit": text(r[12]) or None,
                           "picklist": text(r[13]) or None, "repeat": text(r[14]),
                           "gdsn_mandatory": text(r[15]), "functional_mandatory": text(r[16]),
                           "dependency": text(r[17]) or None, "scope": text(r[28]),
                           "retired": bool(text(r[2])), "replaced_by": text(r[1]) or None}

        bricks = {}
        for r in workbook["Bricks"].iter_rows(min_row=5, values_only=True):
            if yes(r[1]) and (code := text(r[0])).isdigit():
                bricks[code] = {"title_en": text(r[2]), "title_nl": text(r[3]), "title_fr": text(r[17]),
                                "path": [text(r[i]) for i in (8, 11, 14)],
                                "includes_en": text(r[4]), "excludes_en": text(r[6]),
                                "includes_nl": text(r[5]), "includes_fr": text(r[21])}

        fixed = [text(r[1]) for r in workbook["Fixed attribs for all Bricks"].iter_rows(
                 min_row=5, values_only=True) if yes(r[2]) and text(r[1]) in fields]
        by_brick = defaultdict(dict)
        for r in workbook["Data for Attributes per Brick"].iter_rows(min_row=5, values_only=True):
            brick, ident = text(r[0]), text(r[1])
            if brick in bricks and ident in fields:
                by_brick[brick][ident] = by_brick[brick].get(ident, False) or yes(r[2])

        conditions = []
        for r in workbook["Validations"].iter_rows(min_row=5, values_only=True):
            ident, trigger, dependent = text(r[0]), text(r[1]), text(r[5])
            if ident and trigger and dependent:
                conditions.append({"rule_id": ident, "if_field_id": trigger, "if_value": text(r[4]),
                                   "required_field_id": dependent})
        picklists = defaultdict(list)
        for r in workbook["Picklists"].iter_rows(min_row=5, values_only=True):
            if key := text(r[0]):
                picklists[key].append([text(value) for value in r[1:]])
        return {"profile": PROFILE, "fields": fields, "bricks": bricks, "fixed": fixed,
                "by_brick": by_brick, "conditions": conditions, "picklists": picklists}
    finally:
        workbook.close()


def load_diy():
    with BUNDLE.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    pinned = json.loads((TASK / "references/sources.json").read_text())
    expected, = [item["sha256"] for item in pinned if item["standard"] == "Benelux DIY, Garden and Pet"]
    if digest != expected:
        raise ValueError("The sector profile workbook does not match its reference checksum")
    if CACHE.is_file():
        cached = json.loads(CACHE.read_text())
        if cached.get("source_sha256") == digest and cached.get("parser_version") == 2:
            return cached
    data = compile_diy(BUNDLE)
    data.update(source_sha256=digest, parser_version=2)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement allows a simultaneous reader to observe a complete inventory.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=CACHE.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            temporary.replace(CACHE)
        finally:
            temporary.unlink(missing_ok=True)
    return data


def requirements_for(data, brick):
    if brick not in data["bricks"]:
        return {"profile": PROFILE, "brick_code": brick, "availability": "brick_unknown", "requirements": []}
    mapping = data["by_brick"].get(brick, {})
    selected = set(data["fixed"]) | set(mapping)
    fields = []
    for ident in sorted(selected):
        field = data["fields"][ident]
        if field["retired"]:
            continue
        fields.append({**field, "fixed": ident in data["fixed"], "brick_mandatory": mapping.get(ident)})
    relevant = {field["field_id"] for field in fields}
    conditions = [row for row in data["conditions"]
                  if row["if_field_id"] in relevant and row["required_field_id"] in relevant]
    picklists = {field["picklist"]: data["picklists"][field["picklist"]] for field in fields
                 if field["picklist"] in data["picklists"]}
    return {"profile": PROFILE, "brick_code": brick, "availability": "available",
            "requirements": fields, "conditional_rules": conditions, "picklists": picklists}


def check_draft(data, observed, brick, catalog_entry):
    """Compute an evidence-gap preview for a declared DIY profile."""
    report = requirements_for(data, brick)
    issues = []
    local_brick = data["bricks"].get(brick)
    if not local_brick or not catalog_entry or not same_scope(local_brick, catalog_entry):
        issues.append({"kind": "unresolved_applicability", "reason": "brick_release_alignment_unverified"})
        return issues
    by_bms = defaultdict(list)
    for field in observed:
        by_bms[field["bms_id"]].append(field)

    missing = []
    for condition in report["requirements"]:
        code = condition["bms_id"]
        existing = by_bms.get(code, [])
        always_required = flag_required(condition)
        if always_required and not existing:
            missing.append({"field_id": condition["field_id"], "bms_id": code, "field_name": condition["name_en"]})
        for field in existing:
            field["profile_field_id"] = condition["field_id"]
            if code == "67":
                field["value"] = field["value"].zfill(14)
            for reason in invalid_profile_value(field, condition, report["picklists"]):
                issues.append({"kind": "invalid_value", "field_id": condition["field_id"],
                               "bms_id": code, "reason": reason})
    if missing:
        issues.append({"kind": "missing_evidence", "reason": "declared_profile_required_fields",
                       "fields": missing})
    if report["conditional_rules"]:
        issues.append({"kind": "unresolved_applicability", "reason": "local_dependencies_pending",
                       "rules": [rule["rule_id"] for rule in report["conditional_rules"]]})
    return issues


def invalid_profile_value(field, condition, picklists):
    """Check the explicit limits and codes supplied by the selected profile."""
    value = field["value"]
    value_format = condition["format"].casefold()
    if isinstance(value, str):
        minimum, maximum = condition["min_length"], condition["max_length"]
        if minimum is not None and len(value) < minimum:
            yield "profile_minimum_length_not_met"
        if maximum is not None and len(value) > maximum:
            yield "profile_maximum_length_exceeded"
    if value_format == "numberpicklist" and type(value) in (float, int):
        precision = condition["precision"]
        amount = Decimal(str(value))
        if not amount.is_finite():
            yield "profile_non_finite_number"
        elif precision is not None and amount.normalize().as_tuple().exponent < -precision:
            yield "profile_decimal_precision_exceeded"
    if not (entries := picklists.get(condition["picklist"])):
        return
    allowed = {entry[0] for entry in entries if entry and entry[0]}
    if not allowed:
        return
    if value_format == "numberpicklist" and field.get("unit_code") not in allowed:
        yield "profile_unit_not_in_picklist"
    elif value_format == "picklist" and str(value) not in allowed:
        yield "profile_value_not_in_picklist"


def flag_required(condition):
    return condition["brick_mandatory"] is True or (
        condition["fixed"] and yes(condition["gdsn_mandatory"]) and not condition["dependency"]
    )


def normalized(value):
    return " ".join(value.split()).casefold()


def same_scope(local, normative):
    return (local["path"] == [item[0] for item in normative["path"][:-1]]
            and normalized(local["title_en"]) == normalized(normative["title"])
            and normalized(local["includes_en"]) == normalized(normative["includes"])
            and normalized(local["excludes_en"]) == normalized(normative["excludes"]))
