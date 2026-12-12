"""Resolve historical source paths without rewriting frozen research manifests."""
from pathlib import Path

OLD_PREFIX = "src/optimization/infobax/"
NEW_PREFIX = "src/apps/emit_measure/algorithms/infobax/"


def relocated_source(name):
    return NEW_PREFIX+name[len(OLD_PREFIX):] if name.startswith(OLD_PREFIX) else name


def historical_source_bytes(root, name):
    data = (Path(root)/relocated_source(name)).read_bytes()
    # Only reverse the mechanical import edit when checking the historical file.
    if name == OLD_PREFIX+"algorithm.py":
        data = data.replace(b"from half_linac.src.shared.beam_matrix", b"from ...shared.beam_matrix")
    return data
