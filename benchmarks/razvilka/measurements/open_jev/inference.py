"""Compatibility entry point for com-kotobalabs/open-jev-deberta-v3-large."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("open_jev")
