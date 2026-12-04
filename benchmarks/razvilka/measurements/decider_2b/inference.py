"""Score the pinned Mapika 2B checkpoint with its native decision head."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decider_runtime import CODE_REV, load
from pinned_peer import run

if __name__ == "__main__":
    run("Mapika/decider-2b", CODE_REV, load)
