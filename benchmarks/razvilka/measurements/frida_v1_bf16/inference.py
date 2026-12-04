"""Reproduce the FRIDA-Decisions V1 release evaluation on CUDA, one request at a time."""
import argparse
import json
import sys
from pathlib import Path

import torch

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parents[1] / "decisions/v1"))
import razvilka_eval as rz
from frida_decisions import Judge


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Short text data/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    judge = Judge.from_pretrained("ai-forever/FRIDA-Decisions", device="cuda", dtype=torch.bfloat16,
                                  revision="e8fc105679af2ab44e4c2e52b65d29db58166083", state_max=512)
    with args.output.open("x", encoding="utf-8") as output:
        for item in rz.load(args.data):
            qid, _ = rz.question(item)
            answer = judge.judge(item["request"])["answers"][qid]
            row = {"id": item["id"], "prediction": rz.decide(item, answer)}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
