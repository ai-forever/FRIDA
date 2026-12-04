"""Replay a local razvilka subset with a pinned T-Decision BF16/vLLM release."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex

from decision_rows import run
from short_protocol import cases, rz


def run_short(client, path, output):
    correct = 0
    answered = 0
    total = 0
    with output.open("x", encoding="utf-8") as sink:
        for item, request in cases(path):
            qid, = request["questions"]
            answer = client.decide(request)["answers"][qid]
            refused = answer.get("type") == "refusal"
            prediction = None if refused else rz.decide(item, answer)
            if prediction is None and not refused:
                raise ValueError(f"Invalid decision for {item['id']}")
            total += 1
            answered += prediction is not None
            correct += prediction == rz.gold_key(item)
            sink.write(json.dumps({"id": item["id"], "prediction": prediction}) + "\n")
    return dict(correct=correct, answered=answered, total=total)


def main(repo,revision):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",nargs="+",type=Path,help="Local JSONL file or Parquet shards, one subset per run")
    cli.add_argument("--output",type=Path,help="New predictions JSONL path")
    cli.add_argument("--url",default="http://127.0.0.1:8000")
    cli.add_argument("--serve-command",action="store_true",help="Print the matching vLLM launch command")
    cli.add_argument("--short-text", action="store_true", help="Use the serial Short text protocol and data/test.jsonl")
    args=cli.parse_args()
    if not args.serve_command and (not args.data or not args.output):
        cli.error("--data and --output are required for inference")
    if args.short_text and not args.serve_command and len(args.data) != 1:
        cli.error("--short-text expects one data/test.jsonl file")
    from huggingface_hub import snapshot_download
    model=Path(snapshot_download(repo,revision=revision))
    if args.serve_command:
        options = (["--max-num-batched-tokens","49152","--no-enable-chunked-prefill","--max-num-seqs","8",
                    "--limit-mm-per-prompt",'{"image":0,"video":0}'] if args.short_text else
                   ["--max-num-batched-tokens","8192","--max-num-seqs","12","--limit-mm-per-prompt",'{"image":2,"video":0}'])
        print(shlex.join(["vllm","serve",str(model),"--served-model-name",repo,"--dtype","bfloat16",
                          "--enforce-eager","--no-enable-prefix-caching","--max-model-len","32768",
                          "--logprobs-mode","raw_logprobs",*options]))
        return
    spec=importlib.util.spec_from_file_location("tdecision_adapter",model/"src/tdecision_adapter.py")
    adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    client=adapter.TDecisionClient(url=args.url,model_path=str(model),backend="vllm")
    async def collect():
        try:
            if client.model!=repo:
                raise ValueError(f"Expected {repo} to be served, found {client.model}")
            return await run(client,args.data,args.output)
        finally:
            await client.aclose()
    if args.short_text:
        try:
            if client.model != repo:
                raise ValueError(f"Expected {repo} to be served, found {client.model}")
            summary = run_short(client, args.data[0], args.output)
        finally:
            client.close()
    else:
        summary=asyncio.run(collect())
    inputs=[]
    for path in args.data:
        with path.open("rb") as f:
            inputs.append(dict(file=path.name,sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    summary.update(model=repo,revision=revision,inputs=inputs)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
