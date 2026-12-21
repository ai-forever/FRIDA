"""Compatibility entry point for Qwen/Qwen3.5-35B-A3B (LLM classifier)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("qwen_35b")
