"""Run Perplexity's pinned reference implementation on one razvilka subset."""
import argparse
import io
import json
import sys
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import razvilka_eval as rz

MODEL = "perplexity-ai/pplx-decider-v1.3"
REVISION = "1e8da83870a39a7213293b152d895c69ca8182e1"


def examples(data, subset):
    files = {
        "default": [data / "short-test.parquet"],
        "long_text": [data / "long/test.parquet"],
        "image": sorted((data / "vision").glob("*.parquet")),
    }[subset]
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["id", "type", "request", "images"]):
            for row in batch.to_pylist():
                yield rz._parse(row)


def payload(item):
    key, q = rz.question(item)
    if q["type"] == "ranking":
        q = dict(q, type="choice")
    if q["type"] == "noul" and q.get("criteria") == {}:
        q = dict(q, criteria=None)
    request = dict(state=item["request"]["state"], questions={key: q})
    if item["images"]:
        request["images"] = []
        for image in item["images"]:
            with Image.open(io.BytesIO(image["bytes"])) as im:
                request["images"].append(im.convert("RGB"))
    return request


def run(data, subset, output, decide):
    rows = examples(data, subset)
    sizes = [1] * 4030 if subset == "image" else json.loads((HERE / "batches.json").read_text())[subset]
    seen = set()
    with output.open("x", encoding="utf-8") as sink:
        for size in sizes:
            items = list(islice(rows, size))
            if len(items) != size:
                raise ValueError(f"Incomplete subset {subset}")
            answers = decide([payload(item) for item in items])
            for item, response in zip(items, answers, strict=True):
                key, _ = rz.question(item)
                prediction = rz.decide(item, response["answers"][key])
                if item["id"] in seen or prediction not in rz.options(item):
                    raise ValueError(f"Duplicate ID or invalid prediction for {item['id']}")
                seen.add(item["id"])
                print(json.dumps(dict(id=item["id"], prediction=prediction), ensure_ascii=False), file=sink)
        if next(rows, None) is not None:
            raise ValueError(f"Unexpected extra rows in {subset}")


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Released data directory")
    parser.add_argument("--subset", required=True, choices=["default", "long_text", "image"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = Path(snapshot_download(MODEL, revision=REVISION))
    sys.path.insert(0, str(checkpoint / "source/src"))
    from pplx_decider import Decider

    model = Decider.from_pretrained(checkpoint, fast=False, locate=False)
    run(args.data, args.subset, args.output, model.decide)
