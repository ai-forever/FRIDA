"""Compute the public scorer's IDF overlap baseline from the complete Short text set."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import razvilka_eval as rz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    items = rz.load(args.data)
    distributions = rz.lexical_baseline(items)
    with args.output.open("x", encoding="utf-8") as f:
        for item in items:
            row = {"id": item["id"], "prediction": rz.decide(item, distributions[item["id"]])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
