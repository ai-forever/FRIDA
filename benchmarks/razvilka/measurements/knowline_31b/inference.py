"""Compatibility entry point for PelaAI/KnowLine-31B-Gen2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("knowline_31b")
