"""Replay a local razvilka subset with a pinned T-Decision BF16/vLLM release."""
import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex

from decision_rows import run


def main(repo,revision):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",nargs="+",type=Path,help="Local JSONL file or Parquet shards, one subset per run")
    cli.add_argument("--output",type=Path,help="New predictions JSONL path")
    cli.add_argument("--url",default="http://127.0.0.1:8000")
    cli.add_argument("--serve-command",action="store_true",help="Print the matching vLLM launch command")
    args=cli.parse_args()
    if not args.serve_command and (not args.data or not args.output):
        cli.error("--data and --output are required for inference")
    from huggingface_hub import snapshot_download
    model=Path(snapshot_download(repo,revision=revision))
    if args.serve_command:
        print(shlex.join(["vllm","serve",str(model),"--served-model-name",repo,"--dtype","bfloat16",
                          "--enforce-eager","--no-enable-prefix-caching","--max-model-len","32768",
                          "--max-num-batched-tokens","8192","--max-num-seqs","12","--logprobs-mode","raw_logprobs",
                          "--limit-mm-per-prompt",'{"image":2,"video":0}']))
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
    summary=asyncio.run(collect())
    inputs=[]
    for path in args.data:
        with path.open("rb") as f:
            inputs.append(dict(file=path.name,sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    summary.update(model=repo,revision=revision,inputs=inputs)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
