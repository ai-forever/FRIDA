"""Compatibility entry point for openai/gpt-oss-20b (LLM classifier)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("gpt_oss_20b")
