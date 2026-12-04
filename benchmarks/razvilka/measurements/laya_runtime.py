"""Short text inference for checkpoints supported by laya==0.3.20."""
import argparse
import json
import sys
from pathlib import Path

import laya
import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import razvilka_eval as rz


def run(repo, revision, subfolder=None):
    parser = argparse.ArgumentParser(description=f"Score {repo} on Short text with laya==0.3.20")
    parser.add_argument("--data", type=Path, required=True, help="Short text data/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Local checkpoint directory containing rl_agent_config.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    folder = args.model_dir
    if folder is None:
        prefix = subfolder + "/" if subfolder else ""
        patterns = [prefix + f for f in ("rl_agent_config.json", "model.safetensors", "encoder/*", "tokenizer/*")]
        folder = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns)) / prefix
    agent = laya.load(str(folder), device=args.device)
    with args.output.open("x", encoding="utf-8") as out:
        for item in rz.load(args.data):
            qid, question = rz.question(item)
            wire = dict(question, type="choice" if question["type"] == "ranking" else question["type"])
            answers = agent.predict(item["request"]["state"], {qid: wire})["answers"]
            answer = answers[qid]
            distribution = answer["noul"] if question["type"] == "noul" else answer["probabilities"]
            picked = rz.decide(item, distribution)
            if picked is None:
                raise ValueError(f"{item['id']}: no valid decision")
            out.write(json.dumps({"id": item["id"], "prediction": picked}, ensure_ascii=False) + "\n")
