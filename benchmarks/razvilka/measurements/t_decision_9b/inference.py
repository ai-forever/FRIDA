"""Evaluate the BF16 release of T-Decision-1-9B."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t_decision import main

if __name__ == "__main__":
    main("t-tech/T-Decision-1-9B", "a034d52dd1010cdbb832b83f3d8e8332d4025b38")
