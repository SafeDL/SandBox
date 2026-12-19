"""Proxy module to make sg scripts self-contained.

Do NOT modify the main implementation here.
The real implementation lives at: packages/1_vive_tracker/release/vive_tracker.py

This file lets `sg/*.py` do `from vive_tracker import ViveTrackerModule` even when
running from arbitrary working directories.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from types import ModuleType


def _load_parent_vive_tracker() -> ModuleType:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    release_dir = os.path.dirname(script_dir)
    vive_tracker_path = os.path.join(release_dir, "vive_tracker.py")

    if not os.path.exists(vive_tracker_path):
        raise ImportError(f"Cannot find vive_tracker.py at: {vive_tracker_path}")

    # Ensure parent dir is on sys.path for any of its local imports.
    if release_dir not in sys.path:
        sys.path.insert(0, release_dir)

    spec = importlib.util.spec_from_file_location("_release_vive_tracker", vive_tracker_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from: {vive_tracker_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_release_impl = _load_parent_vive_tracker()

# Re-export the public API used by sg scripts.
ViveTrackerModule = _release_impl.ViveTrackerModule

__all__ = ["ViveTrackerModule"]
