"""Compatibility entry point for smolnikov/migom-2b."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("migom_2b")
