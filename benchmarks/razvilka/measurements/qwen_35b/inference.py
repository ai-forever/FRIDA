"""Reproduce the Qwen3.5-35B-A3B zero-shot classifier measurement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v1_chat_classifier import run

if __name__ == "__main__":
    run("qwen/qwen3.5-35b-a3b", 200, {"enabled": False})
