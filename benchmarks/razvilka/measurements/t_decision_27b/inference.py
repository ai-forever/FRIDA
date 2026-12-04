"""Evaluate the BF16 release of T-Decision-1-27B."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t_decision import main

if __name__ == "__main__":
    main("t-tech/T-Decision-1-27B", "26e77203b657719967000fe6682bac465559cf6d")
