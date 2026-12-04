"""Run the multilingual checkpoint of convaiinnovations/laya on Short text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laya_runtime import run

if __name__ == "__main__":
    run("convaiinnovations/laya", "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851", "multilingual")
