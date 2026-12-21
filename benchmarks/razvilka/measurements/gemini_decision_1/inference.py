"""Compatibility entry point for google/gemini-decision-1-20261111."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("gemini_decision_1")
