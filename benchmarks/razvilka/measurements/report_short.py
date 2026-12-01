"""Verify the paired short runs and report exact accuracy and warm HTTP latency."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles

from run_short import DATA_SHA, MODELS, REVISION, cases, compact, rz, sha


def report(folder, data):
    rows = list(cases(data))
    result = {}
    devices = set()
    for arm, (repo, revision) in MODELS.items():
        root = folder / arm
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if (meta["model"], meta["revision"], meta["dataset_revision"], meta["data_sha256"]) != (
                repo, revision, REVISION, DATA_SHA):
            raise ValueError(f"{arm}: model or dataset mismatch")
        devices.add(meta["gpu"])
        records = [json.loads(line) for line in (root / "predictions.jsonl").read_bytes().splitlines()]
        times = []
        for (item, request), row in zip(rows, records, strict=True):
            if (item["id"], sha(compact(request).encode()), rz.gold_key(item)) != (
                    row["id"], row["request_sha256"], row["gold"]):
                raise ValueError(f"{arm}: request order, payload or gold mismatch")
            ms = row["ms"]
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"{arm}: invalid latency")
            times.append(ms)
        quality = rz.score(records, [item for item, _ in rows])
        if quality["invalid"] or quality["missing"]:
            raise ValueError(f"{arm}: invalid or missing prediction")
        result[arm] = dict(n=quality["n"], correct=quality["correct"], accuracy_pct=100 * quality["accuracy"],
                           p50_ms=median(times), p95_ms=quantiles(times, n=100, method="inclusive")[94])
    if len(devices) != 1:
        raise ValueError("Expected the same physical H100 for every arm")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path, help="Local copy of the pinned public test.jsonl")
    args = parser.parse_args()
    if args.data is None:
        from huggingface_hub import hf_hub_download
        from run_short import DATASET
        args.data = Path(hf_hub_download(DATASET, "data/test.jsonl", repo_type="dataset", revision=REVISION))
    print(json.dumps(report(args.folder, args.data), indent=2))
