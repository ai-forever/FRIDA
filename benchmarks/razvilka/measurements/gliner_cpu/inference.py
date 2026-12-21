"""Compatibility entry point for fastino/GLiNER2.5-multi-Decide (CPU)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("gliner_cpu")
