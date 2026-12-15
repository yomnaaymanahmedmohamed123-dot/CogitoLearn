"""Load an additions/ module by file path.

Service directories start with digits (``4_adaptive_pedagogy``) and are
loaded both as namespace packages and as top-level modules, so normal
relative imports into ``additions/`` are unreliable. Loading by path is
the one mechanism that works in every entry point (coordinator, FastAPI
gateway, tests). Modules are cached in ``sys.modules`` under a stable
``cogitolearn_additions.<name>`` key.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parent.parent


def load_addition(service: str, addition: str, module_file: str) -> ModuleType:
    """Return the (cached) module at services/<service>/additions/<addition>/<module_file>."""
    key = f"cogitolearn_additions.{addition}.{Path(module_file).stem}"
    cached = sys.modules.get(key)
    if cached is not None:
        return cached
    path = _REPO_ROOT / "services" / service / "additions" / addition / module_file
    if not path.is_file():
        raise ImportError(f"addition module not found: {path}")
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load addition module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module
