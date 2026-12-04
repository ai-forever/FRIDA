"""Measure the BF16 StartLux 4B Instant release with its bidirectional vLLM plugin."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decision_rows import run

MODEL="startlux-models/StartLux-Decision-v1.1-4B-Instant"
REVISION="416088f77cfce09633906a3675c7cd2e5dabcf10"
PLUGIN="f081ff143392d19b4c0a428015daea14a07c1fa3"


class Client:
    def __init__(self,http):
        self.http=http

    async def adecide(self,request):
        response=await self.http.post("/v1/systemone",json=request)
        if response.status_code==422 and "maximum context length" in response.text:
            qid,=request["questions"]
            return {"answers":{qid:{"type":"refusal","reason":"context limit"}}}
        response.raise_for_status()
        return response.json()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",nargs="+",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--url",default="http://127.0.0.1:8090")
    args=cli.parse_args()
    import httpx
    async def collect():
        async with httpx.AsyncClient(base_url=args.url,timeout=300,trust_env=False) as http:
            health=await http.get("/health")
            health.raise_for_status()
            info=health.json()
            if info.get("model")!=REVISION or info.get("kind")!="instant":
                raise ValueError("Start the pinned StartLux Instant snapshot under its revision directory")
            return await run(Client(http),args.data,args.output)
    stats=asyncio.run(collect())
    inputs=[]
    for path in args.data:
        with path.open("rb") as f:
            inputs.append(dict(file=path.name,sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    stats.update(model=MODEL,revision=REVISION,plugin_revision=PLUGIN,inputs=inputs)
    args.output.with_suffix(".summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
