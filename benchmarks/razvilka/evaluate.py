"""Evaluate a razvilka Model on one released subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import razvilka_eval as rz
from measurements.short_protocol import DATA_SHA, cases
from models import (
    ALL,
    MODEL_REGISTRY,
    Model,
    ModelMeta,
    Options,
    Request,
    get_model_meta,
)
from models.base import Answer

COUNTS = dict(default=735, long_text=4603, image=4030)
DIGESTS = {
    "test.jsonl": DATA_SHA,
    "short-test.parquet": "fb4625a75d3a86e56fd5b32ddf80e6f55332908c4612d6142eef497d6f68329b",
    "long/test.parquet": "77b55ba573295115e56f9cc162dcfa92a862c67e2d971a09b6b60d0bb6843dc2",
}
VISION_DIGEST = "03f056ce30b4bb1237a15a41405c462a7f85b80caa3cff2d5f1065137ce53423"


def inputs(meta: ModelMeta, subset: str, data: Path) -> list[Path]:
    """Verify the complete release before loading a model or contacting a provider."""
    meta.check_subset(subset)
    if subset == "image":
        paths = sorted((data / "vision").glob("*.parquet"))
        manifest = hashlib.sha256()
        for path in paths:
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            manifest.update(f"{digest}  vision/{path.name}\n".encode())
        if manifest.hexdigest() != VISION_DIGEST:
            raise ValueError(f"Missing or changed vision shards under {data}")
        return paths
    name = "test.jsonl" if meta.short_jsonl or meta.ordered_short else "short-test.parquet"
    if subset == "long_text":
        name = "long/test.parquet"
    path = data / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
            raise ValueError(f"Different release of {path}")
    return [path]


def examples(paths: list[Path], ordered_short: bool = False) -> Iterator[dict]:
    if ordered_short:
        if len(paths) != 1:
            raise ValueError("Expected one Short text JSONL file")
        for item, request in cases(paths[0]):
            yield dict(item, request=request)
        return
    for path in paths:
        if path.suffix == ".jsonl":
            yield from rz.load(path)
        else:
            import pyarrow.parquet as pq

            columns = ["id", "task", "type", "request", "images", "gold"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=columns):
                for row in batch.to_pylist():
                    yield rz._parse(row)


def _batches(items, sizes):
    rows = iter(items)
    if isinstance(sizes, int):
        if sizes <= 0:
            raise ValueError("Batch size must be positive")
        while batch := list(islice(rows, sizes)):
            yield batch
    else:
        for size in sizes:
            batch = list(islice(rows, size))
            if size <= 0 or len(batch) != size:
                raise ValueError("Invalid or incomplete batch plan")
            yield batch
        if next(rows, None) is not None:
            raise ValueError("Extra rows after the last planned batch")


def predict_rows(
    model: Model, items: Iterable[dict], batches=1
) -> Iterator[tuple[dict, Answer, str | None]]:
    """Only public request fields cross the model boundary. Keep gold on the evaluator side."""
    seen = set()
    for batch in _batches(items, batches):
        requests: list[Request] = []
        for item in batch:
            if item["id"] in seen:
                raise ValueError(f"Duplicate item {item['id']}")
            seen.add(item["id"])
            requests.append(
                Request(
                    id=item["id"],
                    type=item["type"],
                    request=item["request"],
                    images=item.get("images") or [],
                )
            )
        for item, answer in zip(batch, model.predict(requests), strict=True):
            refused = isinstance(answer, dict) and answer.get("type") == "refusal"
            key = None if refused else rz.decide(item, answer)
            if key is None and answer is not None and not refused:
                raise ValueError(f"{item['id']}: invalid answer")
            yield item, answer, key


def evaluate(
    model: Model, items: Iterable[dict], output: Path, *, batches=1, trace=False, raw=None, expected=None
) -> dict:
    """Write predictions and compute top-one accuracy over all items, including refusals."""
    counts = dict(correct=0, answered=0, total=0)
    with output.open("x", encoding="utf-8") as sink:
        for item, answer, key in predict_rows(model, items, batches):
            gold = rz.gold_key(item)
            row = dict(id=item["id"], prediction=key)
            if trace:
                row.update(gold=gold, answer=answer)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=sink)
            if raw is not None:
                print(
                    json.dumps(dict(id=item["id"], answer=answer), ensure_ascii=False, allow_nan=False),
                    file=raw,
                )
            counts["total"] += 1
            counts["answered"] += key is not None
            counts["correct"] += key == gold
    if not counts["total"] or expected is not None and counts["total"] != expected:
        raise ValueError(
            f"Unexpected item count {counts['total']}, expected {expected or 'nonempty input'}"
        )
    counts["accuracy"] = counts["correct"] / counts["total"]
    return counts


def run(meta: ModelMeta, options: Options, data: Path, output: Path) -> dict:
    paths = inputs(meta, options.subset, data)
    summary = output.with_suffix(".summary.json")
    if output.exists() or summary.exists():
        raise FileExistsError(f"Use a fresh output and summary path for {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    items = examples(paths, meta.ordered_short and options.subset == "default")
    batches = meta.batch_sizes(options.subset)
    with meta.load_model(options) as model:
        stats = evaluate(model, items, output, batches=batches, expected=COUNTS[options.subset])
    stats.update(
        key=meta.key,
        model=meta.name,
        revision=meta.revision,
        subset=options.subset,
        dataset_revision="a212bcbe9b123c4469bcbb6f8efa1f685458dfb6",
    )
    if options.checkpoint:
        stats["checkpoint_source"] = "local override (revision not verified)"
    with summary.open("x", encoding="utf-8") as sink:
        json.dump(stats, sink, indent=2)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List models without loading weights")
    parser.add_argument("--model", help="Model key or alias (jina, nemotron, pplx)")
    parser.add_argument("--subset", default="default", choices=ALL)
    parser.add_argument("--data", type=Path, default=Path("razvilka-data/data"))
    parser.add_argument("--output", type=Path, help="New predictions JSONL file")
    parser.add_argument("--served-name", help="Served model alias for FRIDA or Clef")
    parser.add_argument("--url", help="Local model server URL")
    parser.add_argument("--checkpoint", type=Path, help="Local copy of a supported pinned checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Device for Laya")
    args = parser.parse_args()
    if args.list:
        for meta in MODEL_REGISTRY.values():
            print(meta.key, ",".join(meta.subsets), meta.name, "(OpenRouter)" if meta.hosted else "")
        return
    if not args.model:
        parser.error("Choose --model or --list")
    try:
        meta = get_model_meta(args.model)
        meta.check_subset(args.subset)
    except ValueError as exc:
        parser.error(str(exc))
    options = Options(args.subset, args.checkpoint, args.url, args.device, args.served_name)
    output = args.output or Path("runs") / meta.key / f"{args.subset}.jsonl"
    print(json.dumps(run(meta, options, args.data, output), indent=2))


if __name__ == "__main__":
    main()
