"""Reproduce every published accuracy and coverage count from item predictions."""
import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import razvilka_eval as rz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, help="Local snapshot of the indexed dataset revision")
    args = parser.parse_args()
    index = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    for config in index["configurations"]:
        kwargs = {} if args.dataset_dir else {"revision": index["dataset_revision"]}
        rows = load_dataset(str(args.dataset_dir or index["dataset"]), config, split="test", **kwargs)
        items = [rz._parse(r) for r in rows.select_columns(["id", "task", "type", "gold", "request"])]
        ids = {item["id"] for item in items}
        for model in index["models"]:
            entry = model["results"].get(config)
            if entry is None:
                continue
            with (ROOT / entry["predictions"]).open(encoding="utf-8") as f:
                predictions = [json.loads(line) for line in f]
            if len(predictions) != len(ids) or {r["id"] for r in predictions} != ids:
                raise ValueError(f"Incomplete or duplicate predictions for {model['model']} / {config}")
            report = rz.score(predictions, items)
            if report["invalid"]:
                raise ValueError(f"Invalid decisions in {entry['predictions']}")
            counts = report["correct"], report["n"] - report["missing"], report["n"]
            if counts != (entry["correct"], entry["answered"], entry["total"]):
                raise ValueError(f"Counts differ for {entry['predictions']}: {counts}")
            if not (ROOT / entry["inference"]).is_file():
                raise FileNotFoundError(entry["inference"])
            print(f"{model['model']} / {config}: {counts[0]}/{counts[2]} correct, {counts[1]} answered")


if __name__ == "__main__":
    main()
