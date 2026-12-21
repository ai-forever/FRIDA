"""Compatibility entry point for startlux-models/StartLux-Decision-v1.1-4B-Instant."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("startlux_4b")
