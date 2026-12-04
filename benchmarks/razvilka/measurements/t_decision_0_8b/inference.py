"""Evaluate the BF16 release of T-Decision-1-0.8B."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t_decision import main

if __name__ == "__main__":
    main("t-tech/T-Decision-1-0.8B", "5dc30f6f882da2d23cbadf9c26169d7f1594e27b")
