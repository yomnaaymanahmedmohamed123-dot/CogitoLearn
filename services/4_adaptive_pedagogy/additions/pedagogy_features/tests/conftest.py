"""Make the feature modules importable (same sys.path style as the repo)."""

import sys
from pathlib import Path

_features_root = Path(__file__).resolve().parent.parent
if str(_features_root) not in sys.path:
    sys.path.insert(0, str(_features_root))
