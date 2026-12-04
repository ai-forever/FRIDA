"""Score migom-2b with its native decision head and pinned parent code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decider_runtime import load
from pinned_peer import run

if __name__ == "__main__":
    run("smolnikov/migom-2b", "ca57eefc5186c894b4f224804a13175f95446d08", load)
