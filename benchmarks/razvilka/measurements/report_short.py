"""Verify the paired short runs and report exact accuracy and warm HTTP latency."""
import argparse
import json
from pathlib import Path

from frida_18b import inference as frida_18b
from frida_28b import inference as frida_28b
from clef import inference as clef
from clef_flash import inference as clef_flash
from short_protocol import DATASET, DATA_SHA, REVISION, cases, summarize


def report(folder, data):
    rows = list(cases(data))
    result = {}
    devices = set()
    for model in (frida_18b, frida_28b, clef, clef_flash):
        root = folder / model.NAME
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if (meta["model"], meta["revision"], meta["dataset_revision"], meta["data_sha256"]) != (
                model.REPO, model.REVISION, REVISION, DATA_SHA):
            raise ValueError(f"{model.NAME}: model or dataset mismatch")
        devices.add(meta["gpu"])
        result[model.NAME] = summarize(root / "predictions.jsonl", rows)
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
        args.data = Path(hf_hub_download(DATASET, "data/test.jsonl", repo_type="dataset", revision=REVISION))
    print(json.dumps(report(args.folder, args.data), indent=2))
