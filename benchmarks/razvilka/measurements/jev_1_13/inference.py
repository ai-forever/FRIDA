"""Reproduce the Jev 1.13 Short text evaluation, including the service's choice tie-break."""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import razvilka_eval as rz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"}
    with args.output.open("x", encoding="utf-8") as out:
        for item in rz.load(args.data):
            qid, q = rz.question(item)
            wire = {"type": "choice" if q["type"] == "ranking" else q["type"], "instructions": q["instructions"]}
            if q.get("criteria") is not None:
                wire["criteria"] = q["criteria"]
            body = {"model": "typesafe/jev-1.13", "state": item["request"]["state"], "questions": {qid: wire}}
            request = urllib.request.Request("https://openrouter.ai/api/alpha/decisions",
                                             data=json.dumps(body, ensure_ascii=False).encode(), headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response:
                reply = json.load(response)
            if reply["model"] != "typesafe/jev-1.13-20260917":
                raise ValueError(f"Unexpected model version: {reply['model']}")
            answer = reply["answers"][qid]
            picked = rz.decide(item, answer)
            if answer["type"] == "choice":
                preferred, probs = answer["choice"], answer["probabilities"]
                if probs[preferred] == max(probs.values()):
                    picked = preferred
            out.write(json.dumps({"id": item["id"], "prediction": picked}, ensure_ascii=False) + "\n")
