"""Compatibility entry point for typesafe/jev-1.14-20261014."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("jev_1_14")
