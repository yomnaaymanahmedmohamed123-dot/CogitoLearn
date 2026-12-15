import sys
from pathlib import Path

# Make the addition importable without installing it:
# tests/ -> add07_misconception_clustering/ (module) and its parent
# (so `add07_misconception_clustering` also resolves as a package).
ADDITION_DIR = Path(__file__).resolve().parents[1]
for path in (str(ADDITION_DIR), str(ADDITION_DIR.parent)):
    if path not in sys.path:
        sys.path.insert(0, path)
