"""Read the pinned normative GPC publication."""

import json
from pathlib import Path
from zipfile import ZipFile

TASK = Path(__file__).resolve().parents[1]
RELEASE = "2026-11"


def load_catalog():
    with ZipFile(TASK / f"references/raw/gpc/{RELEASE}/schema.zip") as archive:
        member, = [name for name in archive.namelist()
                   if name.startswith("GPC ") and name.endswith(".json")]
        schema = json.loads(archive.read(member))["Schema"]

    def visit(nodes, ancestors=()):
        for node in nodes:
            if not node["Active"]:
                continue
            code = str(node["Code"])
            path = (*ancestors, (code, node["Title"].strip()))
            children = node.get("Childs") or []
            if node["Level"] == 4:
                attributes = {str(attr["Code"]): {
                    "title": attr["Title"].strip(),
                    "values": {str(value["Code"]): value["Title"].strip()
                               for value in attr.get("Childs") or [] if value["Active"]},
                } for attr in children if attr["Active"]}
                yield code, {"title": path[-1][1], "path": path, "attributes": attributes,
                             "includes": node.get("Definition") or "",
                             "excludes": node.get("DefinitionExcludes") or ""}
            else:
                yield from visit(children, path)

    return dict(visit(schema))
