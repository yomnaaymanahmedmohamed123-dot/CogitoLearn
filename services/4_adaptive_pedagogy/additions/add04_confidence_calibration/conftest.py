"""Make this addition importable by bare module name, from any working directory."""

import sys
from pathlib import Path

_ADDITION_DIR = Path(__file__).resolve().parent
if str(_ADDITION_DIR) not in sys.path:
    sys.path.insert(0, str(_ADDITION_DIR))
