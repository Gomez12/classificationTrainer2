"""Load fingerprinted class roles for controlled ETIM experiments."""

from runtime.class_roles import load_class_roles, title_anchor
from tools.retrieval_session import checksum


def load_anchors(spec, catalogs):
    if checksum(spec["path"]) != spec["sha256"]:
        raise ValueError("Class anchors changed")
    return load_class_roles(spec["path"], catalogs)
