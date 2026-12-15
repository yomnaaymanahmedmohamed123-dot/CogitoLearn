"""
Import bootstrap for the CogitoLearn paper features.
=====================================================
The original repository (``cogitolearn_v2``) is NOT modified by these
features.  Service 4 modules import each other by bare package names
(``bkt_engine...``, ``config``, ``common.contracts``), which only resolve
when the repository root and the service root are on ``sys.path`` — the
same convention the repository's own tests use.  Importing this module
performs that path setup once, so every feature module can simply do
``from _bootstrap import ensure_service4_on_path; ensure_service4_on_path()``
before importing Service 4 code.

The repository location can be overridden with the ``COGITOLEARN_V2_ROOT``
environment variable; by default it is resolved relative to this file:
``<workspace>/cogitolearn_paper_20261211/features/_bootstrap.py`` ->
``<workspace>/cogitolearn_v2``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo_root() -> Path:
    """Location of the cogitolearn_v2 repository (env override wins)."""
    override = os.environ.get("COGITOLEARN_V2_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    # Merged layout: services/4_adaptive_pedagogy/additions/pedagogy_features/
    # Walk up until the repository root (the dir holding services/4_...).
    for parent in Path(__file__).resolve().parents:
        if (parent / "services" / "4_adaptive_pedagogy").is_dir():
            return parent
    # Standalone layout fallback: <workspace>/cogitolearn_v2
    return Path(__file__).resolve().parents[2] / "cogitolearn_v2"


def service4_root() -> Path:
    """Location of Service 4 (adaptive pedagogy) inside the repository."""
    return repo_root() / "services" / "4_adaptive_pedagogy"


def ensure_service4_on_path() -> Path:
    """Insert repo root + Service 4 root into sys.path (idempotent)."""
    root = repo_root()
    svc = service4_root()
    if not svc.is_dir():
        raise FileNotFoundError(
            f"CogitoLearn Service 4 not found at {svc}. "
            "Set COGITOLEARN_V2_ROOT to the cogitolearn_v2 checkout."
        )
    for path in (str(root), str(svc)):
        if path not in sys.path:
            sys.path.insert(0, path)
    return svc
