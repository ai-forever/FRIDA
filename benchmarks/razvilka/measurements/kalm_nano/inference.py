"""Compatibility entry point for KaLM-Embedding/KaLM-Reranker-V1-Nano-R2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compat import main

if __name__ == "__main__":
    main("kalm_nano")
