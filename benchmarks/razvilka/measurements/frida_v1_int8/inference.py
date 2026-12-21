"""Compatibility entry point for ai-forever/FRIDA-Decisions (ONNX INT8 CPU)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("frida_v1_int8")
