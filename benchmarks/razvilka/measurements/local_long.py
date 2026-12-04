"""Replay a long Parquet candidate on an already running FRIDA or Clef server."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from decision_rows import run


class LongClient:
    def __init__(self,http,alias,frida,image=False):
        self.http=http
        self.alias=alias
        self.frida=frida
        self.image=image

    async def adecide(self,request):
        if self.image:
            images = [uri.split(",", 1)[1] for uri in request["images"]]
            body = dict(request, images=images)
            response = await self.http.post("/pooling", json={"model": self.alias, "data": body})
            response.raise_for_status()
            return response.json()["data"]
        state=request["state"]
        if not isinstance(state,str):
            state=json.dumps(state,ensure_ascii=False,sort_keys=True,separators=(",",":"))
        body=dict(request,state=state)
        if body.get("images"):
            raise ValueError("This entry point measures the text-only long track")
        route="/pooling" if self.frida else "/v1/systemone"
        payload={"model":self.alias,"data":body} if self.frida else dict(model=self.alias,**body)
        res=await self.http.post(route,json=payload)
        qid,=request["questions"]
        if res.status_code==400 and any(x in res.text.lower() for x in ("context","too long","maximum","tokens")):
            return {"answers":{qid:{"type":"refusal","reason":"context limit","http_status":400}}}
        res.raise_for_status()
        reply=res.json()
        if self.frida:
            return reply["data"]
        if reply["usage"]["input_tokens"]>=16384:
            return {"answers":{qid:{"type":"refusal","reason":"context limit"}}}
        return reply


def main(repo,revision,alias,frida,image=False):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    args=parser.parse_args()
    import httpx
    async def collect():
        async with httpx.AsyncClient(base_url=args.url,timeout=300,trust_env=False) as http:
            res=await http.get("/v1/models")
            res.raise_for_status()
            if alias not in {m["id"] for m in res.json()["data"]}:
                raise ValueError(f"Expected served model {alias!r}")
            return await run(LongClient(http,alias,frida,image),args.data,args.output)
    stats=asyncio.run(collect())
    inputs=[]
    for path in args.data:
        with path.open("rb") as f:
            inputs.append(dict(file=path.name,sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    stats.update(model=repo,revision=revision,inputs=inputs)
    args.output.with_suffix(".summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
