"""Short text input, pinned checkpoint resolution and prediction output for native GPU peers."""
import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import razvilka_eval as rz


def run(repo, revision, load):
    parser = argparse.ArgumentParser(description=f"Score {repo} on Short text")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned weight snapshot")
    args = parser.parse_args()
    path = args.model_dir or Path(snapshot_download(repo, revision=revision))
    predict = load(path)
    with args.output.open("x", encoding="utf-8") as out:
        for item in rz.load(args.data):
            prediction = predict(item)
            if prediction is not None and rz.decide(item, prediction) is None:
                raise ValueError(f"{item['id']}: invalid decision")
            out.write(json.dumps({"id":item["id"], "prediction":prediction}, ensure_ascii=False) + "\n")
