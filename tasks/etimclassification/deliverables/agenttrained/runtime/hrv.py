"""Resolve the heat-recovery classes for explicitly identified EPBD products."""

from math import log
import re

import torch

from .class_verification import proposal_confidence, verify_prompt
from .decisions import safe_evidence
from .epbd import MOTOR_FEATURES, product_sheet

CODES = ("EC011285", "EC011286")
CATEGORIES = {
    "fr": "Groupe de ventilation double avec récupération de chaleur",
    "nl": "Ventilatiegroep met 2 luchtstromen en met warmteterugwinning",
}
INTENDED_USE = {
    "EC011285": "residential ventilation for a house or a single dwelling",
    "EC011286": "non-residential ventilation for commercial, institutional or industrial premises",
}
BYPASS_FIELDS = {"fr": "By-pass été:", "nl": "Zomer by-pass:"}
BYPASS_VALUES = {"complete": True, "incomplete": True, "no by-pass": False}
NUMBER = r"([0-9]+(?:[.,][0-9]+)?)"
MEASUREMENTS = (
    re.compile(rf"(?:Débit|Debiet) [0-9]+: {NUMBER} m³/h"),
    re.compile(rf"(?:Puissance max\. ventilateur|Max\. vermogen ventilator) [0-9]+: {NUMBER} W"),
    re.compile(rf"Rendement [0-9]+: {NUMBER}\s*%"),
)


def eligible_pair(row, locale, evidence, catalog):
    category = CATEGORIES.get(locale)
    if (category and product_sheet(row) == "4-4"
            and evidence.split(" | ", 1)[0].casefold() == category.casefold()
            and all(code in catalog["Class"] for code in CODES)):
        return CODES
    return ()


def application_prompt(catalog, release, evidence, code, locale):
    return ("Verify the intended use of the complete heat recovery ventilation unit. "
            "Airflow ratings can overlap for residential and non-residential units. "
            "Answer 001 if the proposed use fits, 002 if it does not fit, or X if evidence is insufficient.\n"
            f"Proposed use: {INTENDED_USE[code]}.\n"
            f"Product: {safe_evidence(evidence[:630])}\n001: Fits\n002: Does not fit")


def bypass_feature(evidence, locale):
    """Return the explicit workbook bypass field when declared unambiguously."""
    field = BYPASS_FIELDS[locale]
    values = {part[len(field):].strip().casefold() for part in evidence.split(" | ")
              if part.startswith(field)}
    value = BYPASS_VALUES.get(values.pop()) if len(values) == 1 else None
    return {"EF022201": value} if value is not None else {}


def declared_features(evidence, locale, policy):
    values = bypass_feature(evidence, locale) if policy.get("bypass_feature") else {}
    if policy.get("legacy_motor_feature"):
        source_name, _, translations = MOTOR_FEATURES[locale]
        motors = set()
        for part in evidence.split(" | ")[3:]:
            if match := re.fullmatch(rf"{re.escape(source_name)} ([12]): (\w+)", part):
                motors.add((match[1], translations.get(match[2].upper())))
        dc = translations["DC"]
        ac = translations["AC"]
        if motors in ({("1", dc), ("2", dc)}, {("1", ac), ("2", ac)}):
            values["EF022074"] = ("1", dc) in motors
    return values


def observations(evidence):
    fields = evidence.split(" | ")[3:]
    found = [[float(match[1].replace(",", ".")) for field in fields if (match := pattern.fullmatch(field))]
             for pattern in MEASUREMENTS]
    flows, power, efficiency = found
    airflow, watts, heat = max(flows, default=0), max(power, default=0), min(efficiency, default=0)
    if airflow > 0 and watts > 0 and 0 < heat <= 100:
        return (log(airflow), log(watts), heat)
    return None


def profile_log_odds(values, weights):
    intercept, *slopes = weights
    return intercept + sum(value * slope for value, slope in zip(values, slopes, strict=True))


def combine_role(evidence, code, margin, profile):
    if profile and (values := observations(evidence)):
        signed = margin if code == CODES[1] else -margin
        score = profile_log_odds(values, profile["weights"]) + profile["semantic_weight"] * signed
        return (CODES[1] if score >= 0 else CODES[0]), abs(score)
    return code, margin


def rank_pair(model, catalog, release, evidence, locale, codes, adapter, prompt_name="catalog"):
    prompt = {"catalog": verify_prompt, "application": application_prompt}[prompt_name]
    prompts = [model.encode(prompt(catalog, release, evidence, code, locale)) for code in codes]
    with model.use_adapter(adapter), torch.inference_mode():
        logits = model.logits(prompts, [2] * len(prompts))
    scores = proposal_confidence(torch.cat((logits[:, :2], logits[:, -1:]), dim=1))
    first, second = sorted(zip(scores, codes, strict=True), reverse=True)
    return first[1], first[0] - second[0]
