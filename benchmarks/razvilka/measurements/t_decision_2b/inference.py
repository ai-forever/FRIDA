"""Evaluate the BF16 release of T-Decision-1-2B."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t_decision import main

if __name__ == "__main__":
    main("t-tech/T-Decision-1-2B", "e950b63d2acc2a1bb91702fa24ea82594d1f743f")
