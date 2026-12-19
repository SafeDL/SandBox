"""Path helpers for the vendored Vive Tracker tools.

The copied tracker scripts should not depend on machine-specific absolute
paths. Prefer $MMRHP, then $MMRHP_ROOT, and otherwise infer the MMRHP_open root
from the current file location.
"""

from pathlib import Path
import os
import sys


def tracker_root(start_file=None):
    """Return the external/vive_tracker directory."""
    if os.environ.get("VIVE_TRACKER_ROOT"):
        return Path(os.environ["VIVE_TRACKER_ROOT"]).expanduser().resolve()

    start = Path(start_file or __file__).resolve()
    for parent in (start.parent, *start.parents):
        if parent.name == "vive_tracker":
            return parent

    return Path(__file__).resolve().parent


def mmrhp_root(start_file=None):
    """Return the MMRHP_open root directory."""
    root_from_env = os.environ.get("MMRHP") or os.environ.get("MMRHP_ROOT")
    if root_from_env:
        return Path(root_from_env).expanduser().resolve()

    start = Path(start_file or __file__).resolve()
    for parent in (start.parent, *start.parents):
        if (parent / "external" / "op_bridge").is_dir() and (parent / "experiment").is_dir():
            return parent

    root = tracker_root(start_file).parent.parent
    return root.resolve()


def op_bridge_fsm_lab_path(start_file=None):
    """Return op_bridge/op_bridge/fsm_lab_simulation for legacy imports."""
    override = os.environ.get("MMRHP_FSM_LAB_SIMULATION_PATH")
    if override:
        return Path(override).expanduser().resolve()

    return (
        mmrhp_root(start_file)
        / "external"
        / "op_bridge"
        / "op_bridge"
        / "fsm_lab_simulation"
    ).resolve()


def add_op_bridge_fsm_lab(start_file=None):
    """Append the legacy FSM lab simulation module path to sys.path."""
    path = op_bridge_fsm_lab_path(start_file)
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.append(path_str)
    return path


def data_path(*parts, start_file=None):
    """Build a path under external/vive_tracker."""
    return tracker_root(start_file).joinpath(*parts)
