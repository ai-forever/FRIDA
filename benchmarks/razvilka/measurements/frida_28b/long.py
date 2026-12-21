"""Compatibility entry point for ai-forever/FRIDA-Decisions-V2-28B-A2.5B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("frida_28b", "long_text")
