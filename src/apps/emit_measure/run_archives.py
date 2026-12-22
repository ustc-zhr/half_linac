"""Experiment paths below the active machine/backend's runs directory."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4

CONVENTIONAL = "optimization/conventional"
INFOBAX = "optimization/infobax"
CONTINUOUS_BAX = "optimization/continuous_bax"

_PREVIOUS_FOLDERS = {
    CONVENTIONAL: "optimization",
    INFOBAX: "infobax",
    CONTINUOUS_BAX: "multipoint",
}


def new_run(runs, category, suffix=""):
    """Allocate a name only. Workflows create and lock their own directories."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(runs) / category / f"{stamp}{suffix}_{uuid4().hex[:8]}"


def history_dir(runs, category):
    """Prefer the current category, then its previous folder, then the flat root."""
    root = Path(runs)
    folder = root / category
    if not folder.is_dir() and category in _PREVIOUS_FOLDERS:
        folder = root / _PREVIOUS_FOLDERS[category]
    return folder if folder.is_dir() else root


def scan_folders(root, pattern="*"):
    """Find standalone scans in flat exports, a runs root or its quad_scan folder."""
    root = Path(root)
    matches = set(root.glob("scan_" + pattern))
    for folder in (root, root / "quad_scan"):
        matches.update(p for p in folder.glob(pattern) if p.name[:8].isdigit())
    return sorted((p for p in matches if p.is_dir()), key=lambda p: p.name.removeprefix("scan_"))
