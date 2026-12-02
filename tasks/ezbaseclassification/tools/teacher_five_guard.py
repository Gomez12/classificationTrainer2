"""Read shared family and leaf exclusions for expanded training recipes."""

from framework.methodology.state import ROOT, read_json


def training_exclusions(config):
    if source := config.get("catalog_guard"):
        if source not in config["inputs"]:
            raise ValueError("The shared catalog guard requires an input fingerprint")
        guard = read_json(ROOT / source)
        families = set(guard["family_ids"])
        families.update(config.get("additional_protected_families", ()))
        leaves = set(guard["blocked_leaves"])
        return families, leaves
    return set(config["protected_families"]), set(config["blocked_leaves"])
