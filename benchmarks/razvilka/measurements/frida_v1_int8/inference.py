"""Score the released FRIDA-Decisions INT8 model on Short text with ONNX Runtime CPU."""
import argparse
import json
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parents[1] / "decisions/v1"))
import razvilka_eval as rz
from frida_decisions import OnnxJudge

MODEL = "ai-forever/FRIDA-Decisions"
REVISION = "e8fc105679af2ab44e4c2e52b65d29db58166083"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Short text data/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned model revision")
    args = parser.parse_args()
    judge = OnnxJudge.from_pretrained(args.model_dir or MODEL, revision=REVISION, state_max=512, threads=6)
    items = rz.load(args.data)
    with args.output.open("x", encoding="utf-8") as output:
        for item in items:
            qid, _ = rz.question(item)
            answer = judge.judge(item["request"])["answers"][qid]
            row = {"id": item["id"], "prediction": rz.decide(item, answer)}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
