"""Compatibility entry point for t-tech/T-Decision-1-27B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("t_decision_27b")
