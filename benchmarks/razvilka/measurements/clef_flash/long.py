"""Compatibility entry point for Cloudflare/clef-flash."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("clef_flash", "long_text")
