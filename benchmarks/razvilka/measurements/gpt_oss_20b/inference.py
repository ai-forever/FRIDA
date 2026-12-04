"""Reproduce the GPT-OSS-20B zero-shot classifier measurement."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v1_chat_classifier import run

if __name__ == "__main__":
    run("openai/gpt-oss-20b", 4000, {"effort": "low"})
