"""Run smolnikov/kivok-0.3b on Short text with the Laya runtime."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laya_runtime import run

if __name__ == "__main__":
    run("smolnikov/kivok-0.3b", "5739091664dc79eaff3c76396d29279e6cd893d5")
