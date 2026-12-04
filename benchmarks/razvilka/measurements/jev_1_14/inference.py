"""Measure the pinned typesafe/jev-1.14-20261014 decision model."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hosted_decision import main

if __name__ == "__main__":
    main("typesafe/jev-1.14-20261014")
