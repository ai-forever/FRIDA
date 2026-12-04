"""Score Short text against a V1 vLLM pooling server with eight concurrent cold requests.

Install the V1 vLLM plugin and start the server with:

FRIDA_DECISIONS_STATE_MAX=512 vllm serve ai-forever/FRIDA-Decisions \
  --revision e8fc105679af2ab44e4c2e52b65d29db58166083 --dtype bfloat16 \
  --hf-overrides '{"architectures":["FridaDecisionsModel"]}' \
  --io-processor-plugin frida_decisions --no-enable-chunked-prefill \
  --enforce-eager --max-model-len 2048
"""
import argparse
import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import razvilka_eval as rz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Short text data/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="ai-forever/FRIDA-Decisions", help="Served model name")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=600) as client:
        def predict(item):
            qid, _ = rz.question(item)
            body = {"model": args.model, "data": item["request"], "cache_salt": uuid.uuid4().hex}
            response = client.post("/pooling", json=body)
            response.raise_for_status()
            answer = response.json()["data"]["answers"][qid]
            return {"id": item["id"], "prediction": rz.decide(item, answer)}

        with ThreadPoolExecutor(max_workers=8) as pool, args.output.open("x", encoding="utf-8") as output:
            for row in pool.map(predict, rz.load(args.data)):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
