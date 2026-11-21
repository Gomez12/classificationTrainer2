"""Quantify official same-role material contrasts available for independent tests."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from article_material_guard import ArticleMaterialGuard
from catalog_article_role_data import excluded_families
from catalog_breadth_data import Catalog
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=12)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "device": "cpu", "metrics": {}, "material_catalog_inventory": {}}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Checking material attributes in the pinned bilingual catalog")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The pinned catalog bundle changed")
    catalog = Catalog(bundle / manifest["catalog"]["path"])
    guard = ArticleMaterialGuard(catalog)
    contrasts = defaultdict(dict)
    counts = Counter()
    for leaf in catalog.leaves:
        if monotonic() >= args.deadline - 12 or datetime.now(timezone.utc) >= deadline:
            break
        counts["leaves_checked"] += 1
        if variant := guard.variant(leaf):
            value, identity = variant
            contrasts[leaf.rsplit("/", 1)[0], identity].setdefault(value, []).append(leaf)
            counts["leaves_with_typed_material"] += 1
    blocked = excluded_families()
    groups = set()
    branches = Counter()
    material_pairs = Counter()
    available = []
    for (family, _), choices in contrasts.items():
        if len(choices) < 2:
            continue
        counts["catalog_variant_roles"] += 1
        groups.add(family)
        if family in blocked:
            continue
        unique = {value: leaves[0] for value, leaves in choices.items() if len(leaves) == 1}
        if len(unique) < 2:
            continue
        branches[family.split("/", 1)[0]] += 1
        material_pairs.update(unique.keys())
        available.append({"family": family, "leaves": unique})
    path = folder / f"material-catalog-{number:02}.json"
    write_json(path, available)
    result["material_catalog_inventory"] = {**counts, "catalog_families_with_contrasts": len(groups),
        "unused_roles_with_unique_contrasts": len(available),
        "unused_families": len({entry["family"] for entry in available}),
        "unused_by_branch": dict(branches), "unused_material_counts": dict(material_pairs),
        "available_variants": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}}
    result["status"] = "measured" if counts["leaves_checked"] == len(catalog.leaves) else "partial"
    publish("Saved catalog role contrasts and checked all reserved families")


if __name__ == "__main__":
    main()
